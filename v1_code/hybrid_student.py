"""
v1.4 Deployment-Friendly Hybrid CNN-ViT Student Backbone + Native Multi-Scale MTL Decoder.

Replaces pure ViT-Small (O(N^2) attention, stride-16 single-scale tokens) with a
timm hierarchical backbone (default: convnext_tiny.fb_in22k_ft_in1k_384) while
preserving the exact AM-RADIO / RADIOStage1ModelV2 interface:
  - forward_backbone(images_01, return_pyramid=False) -> dict with:
      * 'summary'     : [B, 384] global summary vector (LN + Linear on GAP(stage3))
      * 'spatial'     : [B, 384, H/16, W/16] fused stage2 + upsampled stage3
      * 'mid_spatial' : [B, 384, H/16, W/16] intermediate stage2 projection (for dino_mid)
      * 'pyramid'     : [f0(s4), f1(s8), f2(s16), f3(s32)] when return_pyramid=True

Downstream Stage 2 (NativePyramidMTLModel):
  - Consumes native (stride 4, 8, 16, 32) pyramids WITHOUT ConvTranspose2d waste.
  - Seg + Depth share a high-res FPN edge neck fusing down to stride 4 + progressive
    1/4 -> 1/2 -> 1/1 upsampling with shallow RGB edge skips.
  - Surface Normals use a physically decoupled independent FPN edge branch (preserving
    sharp 90-degree corner discontinuities identified in Phase 0 P0_C0).
  - Registers ImageNet mean/std via register_buffer for CUDAGraph & torch.compile parity.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from eval_utils import profile_model_flops
except ImportError:
    from v1_code.eval_utils import profile_model_flops


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _gn_groups(channels: int, target: int = 8) -> int:
    """Pick the largest GroupNorm group count <= target that divides channels."""
    if channels % target == 0:
        return target
    g = math.gcd(target, channels)
    return max(1, g)


class RADIOHybridStudent(nn.Module):
    """
    Unified hierarchical CNN / Hybrid-ViT student backbone compatible with both
    Stage 1 multi-teacher distillation (RADIOStage1ModelV2) and Stage 2 native
    multi-scale dense MTL decoders (NativePyramidMTLModel).
    """

    def __init__(
        self,
        arch: str = "convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        drop_path_rate: float = 0.05,
        embed_dim: int = 384,
        mid_dim: int = 384,
    ):
        super().__init__()
        self.arch = arch
        self.embed_dim = int(embed_dim)
        self.mid_dim = int(mid_dim)

        self.backbone = timm.create_model(
            arch,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            drop_path_rate=drop_path_rate,
        )
        channels = tuple(int(c) for c in self.backbone.feature_info.channels())
        if len(channels) != 4:
            raise ValueError(f"Expected 4 pyramid stages for {arch}, got {channels}")
        self.pyramid_dims: Tuple[int, int, int, int] = channels  # type: ignore[assignment]
        self.feature_strides = tuple(int(r) for r in self.backbone.feature_info.reduction())

        # Register normalization constants as buffers (no per-step CPU->CUDA tensor creation; CUDAGraph-safe)
        self.register_buffer(
            "img_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        _, _, c2, c3 = self.pyramid_dims
        gn_emb = _gn_groups(self.embed_dim, 8)
        gn_mid = _gn_groups(self.mid_dim, 8)

        # Stage 1 global summary readout: LN + Linear on GAP(stage 3)
        self.sum_norm = nn.LayerNorm(c3)
        self.sum_proj = nn.Linear(c3, self.embed_dim)

        # Stage 1 spatial readout at stride 16: fuse proj_s2(f2) + upsample(proj_s3(f3))
        self.proj_s2 = nn.Sequential(
            nn.Conv2d(c2, self.embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn_emb, self.embed_dim),
        )
        self.proj_s3 = nn.Sequential(
            nn.Conv2d(c3, self.embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn_emb, self.embed_dim),
        )
        self.spatial_fuse = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(
                self.embed_dim,
                self.embed_dim,
                kernel_size=3,
                padding=1,
                groups=self.embed_dim,
                bias=False,
            ),
            nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1, bias=True),
        )

        # Stage 1 intermediate spatial readout at stride 16 (for dino_mid alignment)
        self.mid_proj = nn.Sequential(
            nn.Conv2d(c2, self.mid_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn_mid, self.mid_dim),
        )

    def _normalize_01(self, images_01: torch.Tensor) -> torch.Tensor:
        mean = self.img_mean.to(dtype=images_01.dtype)
        std = self.img_std.to(dtype=images_01.dtype)
        return (images_01 - mean) / std

    def forward_backbone(
        self,
        images_01: torch.Tensor,
        return_pyramid: bool = False,
        only_pyramid: bool = False,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        """
        Args:
            images_01: [B, 3, H, W] float tensor in [0, 1].
            return_pyramid: include native 4-stage list [f0(s4), f1(s8), f2(s16), f3(s32)].
            only_pyramid: skip Stage-1 readout projectors during pure dense Stage-2 inference.
        """
        x = self._normalize_01(images_01)
        raw_feats = self.backbone(x)

        pyramid: List[torch.Tensor] = []
        for feat, expected_c in zip(raw_feats, self.pyramid_dims):
            if feat.ndim == 4 and feat.shape[1] != expected_c and feat.shape[-1] == expected_c:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            pyramid.append(feat)

        if only_pyramid:
            return {"pyramid": pyramid}

        _, _, f2, f3 = pyramid
        summary = self.sum_proj(self.sum_norm(f3.mean(dim=(-2, -1))))

        p2 = self.proj_s2(f2)
        p3_up = F.interpolate(
            self.proj_s3(f3),
            size=f2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        spatial_base = p2 + p3_up
        spatial = spatial_base + self.spatial_fuse(spatial_base)
        mid_spatial = self.mid_proj(f2)

        out: Dict[str, torch.Tensor | List[torch.Tensor]] = {
            "summary": summary,
            "spatial": spatial,
            "mid_spatial": mid_spatial,
        }
        if return_pyramid:
            out["pyramid"] = pyramid
        return out

    def forward(
        self,
        images_01: torch.Tensor,
        return_pyramid: bool = False,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        return self.forward_backbone(images_01, return_pyramid=return_pyramid)


class RGBEdgeStem(nn.Module):
    """Lightweight (<30K params) RGB boundary stem extracting 1/2-res and 1/4-res edge skips."""

    def __init__(self, c_half: int = 32, c_quarter: int = 64):
        super().__init__()
        self.stage_half = nn.Sequential(
            nn.Conv2d(3, c_half, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c_half, 8), c_half),
            nn.GELU(),
            nn.Conv2d(c_half, c_half, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c_half, 8), c_half),
            nn.GELU(),
        )
        self.stage_quarter = nn.Sequential(
            nn.Conv2d(c_half, c_quarter, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c_quarter, 8), c_quarter),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e_half = self.stage_half(x)
        e_quarter = self.stage_quarter(e_half)
        return e_half, e_quarter


class NativeFPNEdgeNeck(nn.Module):
    """
    ConvTranspose2d-free FPN neck for native (stride 4, 8, 16, 32) pyramids.
    Fuses top-down 1/32 -> 1/16 -> 1/8 -> 1/4, merges shallow RGB edge skips,
    and progressively upsamples 1/4 -> 1/2 for crisp dense prediction.
    """

    def __init__(
        self,
        pyramid_dims: Tuple[int, int, int, int],
        mid_dim: int = 128,
        use_edge_refine: bool = True,
    ):
        super().__init__()
        self.mid_dim = int(mid_dim)
        self.out_dim = max(16, self.mid_dim // 2)
        self.use_edge_refine = use_edge_refine
        gn_mid = _gn_groups(self.mid_dim, 8)
        gn_out = _gn_groups(self.out_dim, 8)

        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, self.mid_dim, kernel_size=1, bias=False),
                nn.GroupNorm(gn_mid, self.mid_dim),
                nn.GELU(),
            )
            for c in pyramid_dims
        ])
        self.fuse3 = self._conv_block(self.mid_dim, gn_mid)
        self.fuse2 = self._conv_block(self.mid_dim, gn_mid)
        self.fuse1 = self._conv_block(self.mid_dim, gn_mid)

        if use_edge_refine:
            self.edge_stem: Optional[RGBEdgeStem] = RGBEdgeStem(c_half=32, c_quarter=64)
            self.edge_proj_q = nn.Sequential(
                nn.Conv2d(64, self.mid_dim, kernel_size=1, bias=False),
                nn.GroupNorm(gn_mid, self.mid_dim),
            )
            self.fuse_q = self._conv_block(self.mid_dim, gn_mid)
            self.edge_proj_h = nn.Sequential(
                nn.Conv2d(32, self.out_dim, kernel_size=1, bias=False),
                nn.GroupNorm(gn_out, self.out_dim),
            )
        else:
            self.edge_stem = None

        self.up_half_proj = nn.Sequential(
            nn.Conv2d(self.mid_dim, self.out_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_out, self.out_dim),
            nn.GELU(),
        )
        self.refine_half = self._conv_block(self.out_dim, gn_out)

    @staticmethod
    def _conv_block(channels: int, groups: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )

    def forward(self, pyramid: List[torch.Tensor], rgb: Optional[torch.Tensor] = None) -> torch.Tensor:
        p0, p1, p2, p3 = [proj(f) for proj, f in zip(self.projs, pyramid)]
        x = self.fuse3(p2 + F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse2(p1 + F.interpolate(x, size=p1.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse1(p0 + F.interpolate(x, size=p0.shape[-2:], mode="bilinear", align_corners=False))

        if self.use_edge_refine and self.edge_stem is not None and rgb is not None:
            e_half, e_quarter = self.edge_stem(rgb)
            eq = self.edge_proj_q(e_quarter)
            if eq.shape[-2:] != x.shape[-2:]:
                eq = F.interpolate(eq, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.fuse_q(x + eq)
            x_half = F.interpolate(x, size=e_half.shape[-2:], mode="bilinear", align_corners=False)
            x_half = self.up_half_proj(x_half) + self.edge_proj_h(e_half)
            return self.refine_half(x_half)

        half_hw = (x.shape[-2] * 2, x.shape[-1] * 2)
        x_half = F.interpolate(x, size=half_hw, mode="bilinear", align_corners=False)
        return self.refine_half(self.up_half_proj(x_half))


class ProgressiveTaskHead(nn.Module):
    """Lightweight 1/2 -> 1/1 progressive upsampling dense prediction head."""

    def __init__(self, in_dim: int, out_channels: int):
        super().__init__()
        gn = _gn_groups(in_dim, 8)
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn, in_dim),
            nn.GELU(),
            nn.Conv2d(in_dim, out_channels, kernel_size=1),
        )

    def forward(self, feat_half: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        logits = self.net(feat_half)
        if logits.shape[-2:] != out_hw:
            logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
        return logits


class NativePyramidMTLModel(nn.Module):
    """
    Unified Hybrid CNN-ViT Multi-Task Model consuming native (stride 4, 8, 16, 32) pyramids:
      - Seg + Depth shared FPN edge neck (1/32 -> 1/4 -> 1/2 -> 1/1)
      - Decoupled independent Normal FPN edge branch (protects 90-deg surface discontinuities)
    """

    def __init__(
        self,
        backbone: Optional[RADIOHybridStudent] = None,
        arch: str = "convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained: bool = False,
        drop_path_rate: float = 0.05,
        mid_dim: int = 128,
        normal_mid_dim: int = 96,
        use_edge_refine: bool = True,
    ):
        super().__init__()
        self.backbone = (
            backbone
            if backbone is not None
            else RADIOHybridStudent(arch=arch, pretrained=pretrained, drop_path_rate=drop_path_rate)
        )
        pdims = self.backbone.pyramid_dims
        self.seg_depth_neck = NativeFPNEdgeNeck(pdims, mid_dim=mid_dim, use_edge_refine=use_edge_refine)
        self.normal_neck = NativeFPNEdgeNeck(pdims, mid_dim=normal_mid_dim, use_edge_refine=use_edge_refine)
        self.seg_head = ProgressiveTaskHead(self.seg_depth_neck.out_dim, 13)
        self.depth_head = ProgressiveTaskHead(self.seg_depth_neck.out_dim, 1)
        self.normal_head = ProgressiveTaskHead(self.normal_neck.out_dim, 3)

    def forward_pyramid(self, x: torch.Tensor) -> List[torch.Tensor]:
        out = self.backbone.forward_backbone(x, return_pyramid=True, only_pyramid=True)
        return out["pyramid"]  # type: ignore[return-value]

    def decode_from_pyramid(
        self,
        pyramid: List[torch.Tensor],
        rgb: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat_sd = self.seg_depth_neck(pyramid, rgb)
        feat_nrm = self.normal_neck(pyramid, rgb)
        return (
            self.seg_head(feat_sd, out_hw),
            self.depth_head(feat_sd, out_hw),
            self.normal_head(feat_nrm, out_hw),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pyr = self.forward_pyramid(x)
        return self.decode_from_pyramid(pyr, x, x.shape[-2:])


@torch.no_grad()
def _time_cuda_fn(fn, warmup: int = 25, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    return float(ev_start.elapsed_time(ev_end) / iters)


@torch.no_grad()
def benchmark_fp16_latency(
    model: nn.Module,
    hw: Tuple[int, int] = (288, 384),
    batch_sizes: Tuple[int, ...] = (1, 16),
    device: str = "cuda",
) -> Dict:
    """
    Measures Params/GFLOPs plus Eager FP32, Eager FP16, torch.compile(reduce-overhead) FP16,
    and explicit CUDAGraph FP16 latency at B=1 and B=16 without mutating the caller's model.
    """
    if device.startswith("cuda") and not torch.cuda.is_available():
        return {"hw": list(hw), "error": "CUDA unavailable"}

    model_fp32 = copy.deepcopy(model).to(device=device, dtype=torch.float32).eval()
    flops = profile_model_flops(model_fp32, (1, 3, hw[0], hw[1]))

    batches: Dict[str, Dict[str, Dict[str, float | str]]] = {}
    for bs in batch_sizes:
        x_fp32 = torch.rand(bs, 3, hw[0], hw[1], device=device, dtype=torch.float32)
        res_b: Dict[str, Dict[str, float | str]] = {}

        # 1. Eager FP32
        ms = _time_cuda_fn(lambda: model_fp32(x_fp32))
        res_b["eager_fp32"] = {
            "ms_per_batch": round(ms, 3),
            "ms_per_img": round(ms / bs, 3),
            "fps": round(1000.0 * bs / max(1e-6, ms), 1),
        }

        # 2. Eager FP16
        model_fp16 = copy.deepcopy(model_fp32).half().to(device).eval()
        x_fp16 = x_fp32.half()
        ms = _time_cuda_fn(lambda: model_fp16(x_fp16))
        res_b["eager_fp16"] = {
            "ms_per_batch": round(ms, 3),
            "ms_per_img": round(ms / bs, 3),
            "fps": round(1000.0 * bs / max(1e-6, ms), 1),
        }

        # 3. torch.compile(mode="reduce-overhead") FP16
        try:
            comp_fp16 = torch.compile(model_fp16, mode="reduce-overhead")
            mark_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None)

            def _run_compiled():
                if mark_step is not None:
                    mark_step()
                return comp_fp16(x_fp16)

            ms = _time_cuda_fn(_run_compiled, warmup=20, iters=100)
            res_b["compile_fp16"] = {
                "ms_per_batch": round(ms, 3),
                "ms_per_img": round(ms / bs, 3),
                "fps": round(1000.0 * bs / max(1e-6, ms), 1),
            }
            del comp_fp16
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        except Exception as exc:
            res_b["compile_fp16"] = {"error": str(exc)}

        # 4. Explicit CUDAGraph FP16 (verifies buffer-only normalization is capture-safe)
        try:
            static_x = x_fp16.clone()
            s_stream = torch.cuda.Stream()
            s_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_stream):
                for _ in range(5):
                    _ = model_fp16(static_x)
            torch.cuda.current_stream().wait_stream(s_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = model_fp16(static_x)
            ms = _time_cuda_fn(lambda: graph.replay(), warmup=25, iters=120)
            res_b["cudagraph_fp16"] = {
                "ms_per_batch": round(ms, 3),
                "ms_per_img": round(ms / bs, 3),
                "fps": round(1000.0 * bs / max(1e-6, ms), 1),
            }
            del graph, static_out
        except Exception as exc:
            res_b["cudagraph_fp16"] = {"error": str(exc)}

        del model_fp16
        torch.cuda.empty_cache()
        batches[f"B{bs}"] = res_b

    del model_fp32
    torch.cuda.empty_cache()
    return {
        "hw": [hw[0], hw[1]],
        "flops": flops,
        "batches": batches,
    }
