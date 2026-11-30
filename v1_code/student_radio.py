"""
Compact Unified Student Backbone (ViT-Small, ~22M) + AM-RADIO Per-Teacher Adaptors
+ PHI-S Dual Distillation Loss + Per-Teacher Backbone Gradient Diagnostics.

Architecture follows NVIDIA AM-RADIO / RADIOv2.5 / Theia:
  - Backbone: timm vit_small_patch16_224 (dynamic_img_size=True, embed_dim=384, 12 blocks)
  - Intermediate tap layers [2, 5, 8, 11] exposed for Stage 2 DPT / Multi-Scale Heads
  - Stage 1 Per-Teacher Nonlinear Adaptors:
      * Summary Adaptor: LN(384) -> Linear(384, mid) -> GELU -> Linear(mid, D_t)
      * Spatial Adaptor: Bilinear resize -> LN(384) -> Linear(384, mid) -> GELU -> Linear(mid, D_t)
  - Stage 1 Losses:
      * E2 baseline ('raw_mse'):  raw teacher features + MSE (no PHI-S balancing)
      * E3 main     ('phis_dual'): PHI-S isotropic targets + beta*Cosine + (1-beta)*SmoothL1
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from phis import PHISParams
from teachers import IMAGENET_MEAN, IMAGENET_STD, _normalize


class MLPAdaptor(nn.Module):
    """2-layer nonlinear adaptor (LN -> Linear -> GELU -> Linear) as in AM-RADIO."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        mid = hidden_dim or max(in_dim, out_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, mid),
            nn.GELU(),
            nn.Linear(mid, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RADIOViTSmall(nn.Module):
    """
    Unified ~22M ViT-Small backbone supporting arbitrary input resolution
    and exposing both Stage 1 (summary + spatial) and Stage 2 (4-stage pyramid) features.
    """

    OUT_INDICES = (2, 5, 8, 11)

    def __init__(self, pretrained: bool = True, drop_path_rate: float = 0.05):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch16_224",
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
            drop_path_rate=drop_path_rate,
        )
        self.embed_dim = self.backbone.embed_dim  # 384
        self.patch_size = 16

    def forward_backbone(
        self, images_01: torch.Tensor, return_pyramid: bool = False
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        """
        Args:
            images_01: [B, 3, H, W] float tensor in [0, 1]. H, W should be multiples of 16.
        Returns:
            dict with:
              - 'summary': [B, 384] ([CLS] token after final norm)
              - 'spatial': [B, 384, H/16, W/16] (final patch grid after final norm)
              - 'pyramid' (if return_pyramid): list of 4 tensors [B, 384, H/16, W/16]
        """
        x = _normalize(images_01, IMAGENET_MEAN, IMAGENET_STD)
        B, _, H, W = x.shape
        gh, gw = H // self.patch_size, W // self.patch_size

        if not return_pyramid:
            tokens = self.backbone.forward_features(x)  # [B, 1 + gh*gw, 384]
            summary = tokens[:, 0]
            spatial = tokens[:, 1:].transpose(1, 2).reshape(B, self.embed_dim, gh, gw)
            return {"summary": summary, "spatial": spatial}

        # Extract intermediate blocks [2, 5, 8, 11] for Stage 2 DPT dense decoders
        feats = self.backbone.get_intermediate_layers(
            x,
            n=self.OUT_INDICES,
            reshape=True,
            return_prefix_tokens=True,
            norm=True,
        )
        # Each entry is (spatial [B, C, gh, gw], prefix_tokens [B, 1, C])
        pyramid = [f[0] for f in feats]
        last_spatial, last_prefix = feats[-1]
        summary = last_prefix[:, 0]
        return {"summary": summary, "spatial": last_spatial, "pyramid": pyramid}


class RADIOStage1Model(nn.Module):
    """Wraps RADIOViTSmall + per-teacher Summary & Spatial Adaptors for Stage 1."""

    def __init__(
        self,
        feature_specs: Dict[str, Dict],
        pretrained: bool = True,
        drop_path_rate: float = 0.05,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        self.student = RADIOViTSmall(pretrained=pretrained, drop_path_rate=drop_path_rate)
        self.feature_specs = feature_specs
        self.adaptors = nn.ModuleDict()
        for key, spec in feature_specs.items():
            self.adaptors[key] = MLPAdaptor(
                in_dim=self.student.embed_dim,
                out_dim=spec["dim"],
                hidden_dim=min(hidden_dim, max(self.student.embed_dim, spec["dim"])),
            )

    def forward(
        self,
        images_01: torch.Tensor,
        target_shapes: Dict[str, Tuple[int, ...]],
    ) -> Dict[str, torch.Tensor]:
        out = self.student.forward_backbone(images_01, return_pyramid=False)
        summary = out["summary"]   # [B, 384]
        spatial = out["spatial"]   # [B, 384, H_s, W_s]

        preds: Dict[str, torch.Tensor] = {}
        for key, spec in self.feature_specs.items():
            if key not in target_shapes:
                continue
            if spec["kind"] == "summary":
                preds[key] = self.adaptors[key](summary)
            else:
                _, H_t, W_t, _ = target_shapes[key]
                sp = spatial
                if sp.shape[-2:] != (H_t, W_t):
                    sp = F.interpolate(sp, size=(H_t, W_t), mode="bilinear", align_corners=False)
                sp = sp.permute(0, 2, 3, 1).contiguous()  # [B, H_t, W_t, 384]
                preds[key] = self.adaptors[key](sp)        # [B, H_t, W_t, D_t]
        return preds


def compute_stage1_losses(
    preds: Dict[str, torch.Tensor],
    raw_targets: Dict[str, torch.Tensor],
    phis_params: Optional[Dict[str, PHISParams]],
    loss_mode: str = "phis_dual",
    cos_beta: float = 0.7,
    smooth_l1_beta: float = 1.0,
    feature_weights: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, float]]:
    """
    Compute per-teacher losses and fidelity diagnostics.

    Teacher groupings (equal weight 1/3 per teacher by default):
      - siglip : 0.5 * siglip_sum + 0.5 * siglip_pat
      - dinov2 : 0.5 * dino_cls   + 0.5 * dino_pat
      - dav2   : 1.0 * dav2_pat
    """
    if feature_weights is None:
        feature_weights = {
            "siglip_sum": 0.7,
            "siglip_pat": 0.6,
            "dino_cls": 0.5,
            "dino_pat": 0.6,
            "dav2_pat": 0.5,
        }

    teacher_losses: Dict[str, torch.Tensor] = {}
    metrics: Dict[str, float] = {}

    for key, pred in preds.items():
        tgt = raw_targets[key].float()
        if loss_mode == "phis_dual":
            assert phis_params is not None and key in phis_params
            tgt_eff = phis_params[key].forward(tgt)
            pred_f = pred.float()
            cos_loss = (1.0 - F.cosine_similarity(pred_f, tgt_eff, dim=-1)).mean()
            sl1_loss = F.smooth_l1_loss(pred_f, tgt_eff, beta=smooth_l1_beta)
            loss_k = cos_beta * cos_loss + (1.0 - cos_beta) * sl1_loss
            # For SigLIP summary token, also anchor uncentered hypersphere direction
            # via lossless PHI-S inverse for drop-in zero-shot text alignment!
            if key == "siglip_sum":
                pred_raw = phis_params[key].inverse(pred_f)
                raw_cos_loss = (1.0 - F.cosine_similarity(pred_raw, tgt, dim=-1)).mean()
                loss_k = loss_k + 0.5 * raw_cos_loss
        elif loss_mode == "raw_mse":
            tgt_eff = tgt
            pred_f = pred.float()
            loss_k = F.mse_loss(pred_f, tgt_eff)
        else:
            raise ValueError(f"Unknown loss_mode: {loss_mode}")

        with torch.no_grad():
            cos_sim = F.cosine_similarity(pred.detach().float(), tgt_eff.detach(), dim=-1).mean().item()
            mse_val = F.mse_loss(pred.detach().float(), tgt_eff.detach()).item()
            tgt_var = tgt_eff.detach().var().item() + 1e-8
            r2_val = 1.0 - mse_val / tgt_var
            metrics[f"{key}_cos"] = cos_sim
            metrics[f"{key}_r2"] = r2_val
            metrics[f"{key}_loss"] = float(loss_k.item())

        # Group by teacher prefix
        t_group = "siglip" if key.startswith("siglip") else ("dinov2" if key.startswith("dino") else "dav2")
        w = feature_weights.get(key, 1.0)
        teacher_losses[t_group] = teacher_losses.get(t_group, 0.0) + w * loss_k

    # Average equally across active teachers
    n_t = max(1, len(teacher_losses))
    total_loss = sum(teacher_losses.values()) / n_t
    return total_loss, teacher_losses, metrics


def measure_teacher_backbone_grads(
    model: RADIOStage1Model,
    teacher_losses: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    Measure L2 gradient norm & pairwise cosine of each teacher's loss w.r.t.
    the shared student backbone's last 4 transformer blocks.
    """
    shared_params = [
        p for n, p in model.student.backbone.named_parameters()
        if p.requires_grad and any(f"blocks.{i}." in n for i in (8, 9, 10, 11))
    ]
    grad_vecs: Dict[str, torch.Tensor] = {}
    out: Dict[str, float] = {}
    t_names = sorted(teacher_losses.keys())

    for idx, t_name in enumerate(t_names):
        grads = torch.autograd.grad(
            teacher_losses[t_name],
            shared_params,
            retain_graph=True,
            allow_unused=True,
        )
        flat = torch.cat([g.detach().float().reshape(-1) for g in grads if g is not None])
        grad_vecs[t_name] = flat
        out[f"grad_norm_{t_name}"] = float(flat.norm().item())

    # Ratios and pairwise cosines
    norms = [out[f"grad_norm_{t}"] for t in t_names]
    out["grad_max_min_ratio"] = float(max(norms) / (min(norms) + 1e-12))
    for i in range(len(t_names)):
        for j in range(i + 1, len(t_names)):
            t1, t2 = t_names[i], t_names[j]
            c = F.cosine_similarity(grad_vecs[t1].unsqueeze(0), grad_vecs[t2].unsqueeze(0)).item()
            out[f"grad_cos_{t1}_{t2}"] = float(c)
    return out
