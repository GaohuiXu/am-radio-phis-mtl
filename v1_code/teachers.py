"""
Unified Frozen Multi-Teacher Wrapper for v1 (AM-RADIO + PHI-S).

Three genuinely heterogeneous, large-parameter vision experts (~1.04B total):
  1. siglip  : google/siglip-so400m-patch14-384 (Vision Tower, ~400M)
               -> Summary pooled vector [B, 1152] + Spatial grid [B, 27, 27, 1152]
               -> Text Tower kept available for Zero-Shot Open-Vocab Evaluation!
  2. dinov2  : facebook/dinov2-large (~304M)
               -> [CLS] summary [B, 1024] + Spatial grid [B, H/14, W/14, 1024]
  3. dav2    : depth-anything/Depth-Anything-V2-Large-hf (~335M)
               -> DPT Neck finest fused geometric spatial map [B, 24, 24, 256]
                  (pure 3D geometric depth features right before the 2-conv depth head)

All teachers run strictly in eval() + torch.no_grad() + BF16/FP16.
Each teacher applies its own native pixel normalization so the shared student
receives standard ImageNet-normalized RGB tensors while teachers receive
their exact native preprocessing.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation, AutoTokenizer, SiglipModel


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


def _normalize(x_01: torch.Tensor, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> torch.Tensor:
    m = torch.tensor(mean, device=x_01.device, dtype=x_01.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x_01.device, dtype=x_01.dtype).view(1, 3, 1, 1)
    return (x_01 - m) / s


class HeterogeneousTeacherSuite(nn.Module):
    """
    Holds the 3 frozen large teachers and extracts aligned raw features
    from raw [0, 1] RGB images of arbitrary batch resolution.
    """

    FEATURE_SPECS = {
        "siglip_sum": {"dim": 1152, "kind": "summary"},
        "siglip_pat": {"dim": 1152, "kind": "spatial"},
        "dino_cls": {"dim": 1024, "kind": "summary"},
        "dino_pat": {"dim": 1024, "kind": "spatial"},
        "dav2_pat": {"dim": 256, "kind": "spatial"},
    }

    def __init__(
        self,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        active_teachers: Tuple[str, ...] = ("siglip", "dinov2", "dav2"),
        dav2_grid: int = 24,
        dino_size: int = 336,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.active_teachers = tuple(active_teachers)
        self.dav2_grid = dav2_grid
        self.dino_size = dino_size

        self.siglip_full = None
        self.siglip_vis = None
        self.dinov2 = None
        self.dav2 = None

        if "siglip" in self.active_teachers:
            self.siglip_full = (
                SiglipModel.from_pretrained("google/siglip-so400m-patch14-384", dtype=dtype)
                .to(self.device)
                .eval()
            )
            self.siglip_vis = self.siglip_full.vision_model
            for p in self.siglip_full.parameters():
                p.requires_grad_(False)

        if "dinov2" in self.active_teachers:
            self.dinov2 = (
                AutoModel.from_pretrained("facebook/dinov2-large", dtype=dtype)
                .to(self.device)
                .eval()
            )
            for p in self.dinov2.parameters():
                p.requires_grad_(False)

        if "dav2" in self.active_teachers:
            self.dav2 = (
                AutoModelForDepthEstimation.from_pretrained(
                    "depth-anything/Depth-Anything-V2-Large-hf", dtype=dtype
                )
                .to(self.device)
                .eval()
            )
            for p in self.dav2.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def extract(self, images_01: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            images_01: float32 tensor [B, 3, H, W] in [0, 1] on GPU.

        Returns:
            dict mapping feature keys to float32 tensors:
              - summary keys: [B, C]
              - spatial keys: [B, H_t, W_t, C]
        """
        feats: Dict[str, torch.Tensor] = {}

        if self.siglip_vis is not None:
            # SigLIP-SO400M native resolution is 384x384 -> 27x27 patches
            x_sig = F.interpolate(images_01, size=(384, 384), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            x_sig = _normalize(x_sig, SIGLIP_MEAN, SIGLIP_STD).to(self.dtype)
            out = self.siglip_vis(pixel_values=x_sig)
            feats["siglip_sum"] = out.pooler_output.float()  # [B, 1152]
            B, N, C = out.last_hidden_state.shape
            gs = int(round(N ** 0.5))
            feats["siglip_pat"] = out.last_hidden_state.float().view(B, gs, gs, C)

        if self.dinov2 is not None or self.dav2 is not None:
            # Both DINOv2-L and Depth-Anything-V2-L use patch14 + ImageNet norm
            s = self.dino_size  # 336 -> 24x24 patches (exact multiple of 14)
            x_imp = F.interpolate(images_01, size=(s, s), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            x_imp = _normalize(x_imp, IMAGENET_MEAN, IMAGENET_STD).to(self.dtype)

            if self.dinov2 is not None:
                out_d = self.dinov2(pixel_values=x_imp)
                feats["dino_cls"] = out_d.last_hidden_state[:, 0].float()
                pat = out_d.last_hidden_state[:, 1:].float()
                B, N, C = pat.shape
                gs = int(round(N ** 0.5))
                feats["dino_pat"] = pat.view(B, gs, gs, C)

            if self.dav2 is not None:
                # Extract finest DPT Neck fused geometric features [B, 256, H', W']
                ph, pw = x_imp.shape[-2] // 14, x_imp.shape[-1] // 14
                bb_out = self.dav2.backbone(x_imp)
                neck_out = self.dav2.neck(bb_out.feature_maps, patch_height=ph, patch_width=pw)
                finest = neck_out[-1].float()  # [B, 256, H_d, W_d]
                ds = F.adaptive_avg_pool2d(finest, (self.dav2_grid, self.dav2_grid))
                feats["dav2_pat"] = ds.permute(0, 2, 3, 1).contiguous()  # [B, 24, 24, 256]

        return feats

    @torch.no_grad()
    def extract_siglip_summary(self, images_01: torch.Tensor) -> torch.Tensor:
        """Fast lightweight SigLIP-only summary extraction (avoids running DINO/DA-V2 during ZS eval)."""
        assert self.siglip_vis is not None
        x_sig = F.interpolate(images_01, size=(384, 384), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x_sig = _normalize(x_sig, SIGLIP_MEAN, SIGLIP_STD).to(self.dtype)
        return self.siglip_vis(pixel_values=x_sig).pooler_output.float()

    @torch.no_grad()
    def encode_siglip_texts(self, class_names: List[str], templates: List[str] | None = None) -> torch.Tensor:
        """
        Compute L2-normalized SigLIP text prototypes [num_classes, 1152] for
        Zero-Shot Open-Vocabulary classification evaluation!
        """
        assert self.siglip_full is not None, "SigLIP teacher must be loaded for zero-shot text encoding."
        if templates is None:
            templates = [
                "a photo of a {}.",
                "a clean photo of a {}.",
                "a close-up photo of a {}.",
                "a bright photo of a {}.",
            ]
        tokenizer = AutoTokenizer.from_pretrained("google/siglip-so400m-patch14-384")
        all_embeds = []
        for cls_name in class_names:
            prompts = [t.format(cls_name) for t in templates]
            inputs = tokenizer(prompts, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
            raw_txt = self.siglip_full.get_text_features(**inputs)
            txt = (raw_txt.pooler_output if hasattr(raw_txt, "pooler_output") else raw_txt).float()
            txt = F.normalize(txt, dim=-1).mean(dim=0)
            txt = F.normalize(txt, dim=-1)
            all_embeds.append(txt)
        return torch.stack(all_embeds, dim=0)  # [num_classes, 1152]
