"""
Phase 2 v1.3 Decoupled Multi-Task Decoder & Geometric Consistency Losses.

Redesigned from Phase 0 & pre-validation empirical boundary findings:
  - Phase 0 (P0_C0) proved that a shared 128-dim 1/4-res FPN neck preserves Seg (60.34%)
    and Depth (0.1327) while shrinking params/FLOPs, whereas sharing it with 3D Normals
    degrades Normals (+1.64 deg).
  - Pre-validation also caught that double GradNorm + 16-ch high-res bottlenecks starved heads
    and bloated GFLOPs (+38%). v1.3 therefore uses:
      * Seg + Depth: shared 128-dim 1/4-res `_PyramidFPN` + two `LiteTaskBranch14(128 -> 64 -> ch)`
      * 3D Normals : independent 128-dim 1/4-res `NormalBranch14` (`_PyramidFPN` + `LiteTaskBranch14`)
    cutting params (~24.4M, -5.0% vs v1) and GFLOPs (~31.7G, -9.4% vs v1 @ 288x384).
  - Task losses & single-level 1-bwd GradNorm:
      * Single-level L2-normalized task gradients at the backbone pyramid boundary (`pyr_d`),
        eliminating double-normalization scale mismatches.
      * `seg_ce_dice_loss`: CE (ignore_index=-1) + multi-class soft Dice over valid pixels.
      * 48-signed-permutation `calibrate_nyu_normal_signs` with Gaussian depth smoothing
        and automatic `depth_normal_consistency_loss` gating (`best_cos >= 0.60`).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from phase0_fast_mtl import GPUNYUv2Bank, _BackbonePyramidWrapper
from stage2_mtl import NYUv2MetricTracker, depth_loss, normal_loss, seg_loss
from student_radio import RADIOViTSmall


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    """Return the largest valid GroupNorm group count <= max_groups dividing channels."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def _to_dims_tuple(in_dims: Union[int, Tuple[int, ...], List[int]]) -> Tuple[int, int, int, int]:
    if isinstance(in_dims, int):
        return (in_dims, in_dims, in_dims, in_dims)
    dims = tuple(int(d) for d in in_dims)
    if len(dims) != 4:
        raise ValueError(f"Expected 4 pyramid feature dims, got {dims}")
    return dims  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# v1.3 Clean Decoupled 1/4-Res FPN Architecture
# ---------------------------------------------------------------------------

class RGBEdgeStem(nn.Module):
    """Optional lightweight RGB edge stem (disabled by default; used only if use_edge_refine=True)."""

    def __init__(self, quarter_channels: int = 32):
        super().__init__()
        self.register_buffer(
            "rgb_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.stem = nn.Sequential(
            nn.Conv2d(3, quarter_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(quarter_channels), quarter_channels),
            nn.GELU(),
            nn.Conv2d(quarter_channels, quarter_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(quarter_channels), quarter_channels),
            nn.GELU(),
        )
        self.quarter_channels = quarter_channels

    def forward(self, images_01: torch.Tensor) -> torch.Tensor:
        x = (images_01 - self.rgb_mean.to(dtype=images_01.dtype)) / self.rgb_std.to(dtype=images_01.dtype)
        return self.stem(x)


class _PyramidFPN(nn.Module):
    """
    4-scale FPN neck fusing either uniform-stride ViT pyramids (all H/16, W/16) or
    native multi-scale CNN/hybrid pyramids (H/4, H/8, H/16, H/32) down to 1/4 res.
    """

    def __init__(
        self,
        in_dims: Union[int, Tuple[int, int, int, int]] = (384, 384, 384, 384),
        mid_dim: int = 128,
        native_pyramid: bool = False,
    ):
        super().__init__()
        dims = _to_dims_tuple(in_dims)
        self.native_pyramid = native_pyramid
        self.mid_dim = mid_dim
        self.out_dim = mid_dim

        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(d, mid_dim, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups(mid_dim), mid_dim),
                nn.GELU(),
            )
            for d in dims
        ])

        if not native_pyramid:
            self.up4 = nn.Sequential(
                nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=4, stride=4, bias=False),
                nn.GroupNorm(_gn_groups(mid_dim), mid_dim),
                nn.GELU(),
            )
            self.up2 = nn.Sequential(
                nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=2, stride=2, bias=False),
                nn.GroupNorm(_gn_groups(mid_dim), mid_dim),
                nn.GELU(),
            )
            self.same = self._conv_block(mid_dim)
            self.down2 = nn.Sequential(
                nn.Conv2d(mid_dim, mid_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(_gn_groups(mid_dim), mid_dim),
                nn.GELU(),
            )
        else:
            self.scale_convs = nn.ModuleList([self._conv_block(mid_dim) for _ in range(4)])

        self.fuse3 = self._conv_block(mid_dim)
        self.fuse2 = self._conv_block(mid_dim)
        self.fuse1 = self._conv_block(mid_dim)

    @staticmethod
    def _conv_block(c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c), c),
            nn.GELU(),
        )

    def forward(self, pyramid: List[torch.Tensor]) -> torch.Tensor:
        p0, p1, p2, p3 = [proj(feat) for proj, feat in zip(self.projs, pyramid)]
        if not self.native_pyramid:
            f0 = self.up4(p0)
            f1 = self.up2(p1)
            f2 = self.same(p2)
            f3 = self.down2(p3)
        else:
            f0 = self.scale_convs[0](p0)
            f1 = self.scale_convs[1](p1)
            f2 = self.scale_convs[2](p2)
            f3 = self.scale_convs[3](p3)

        x = self.fuse3(f2 + F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse2(f1 + F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse1(f0 + F.interpolate(x, size=f0.shape[-2:], mode="bilinear", align_corners=False))
        return x


class LiteTaskBranch14(nn.Module):
    """Lightweight 1/4-res -> full H x W head (128 -> 64 -> out_ch), matching P0_C0/LiteDPT capacity."""

    def __init__(self, in_dim: int = 128, head_dim: int = 64, out_channels: int = 13):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(head_dim), head_dim),
            nn.GELU(),
            nn.Conv2d(head_dim, out_channels, kernel_size=1),
        )

    def forward(self, feat_q: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        logits = self.head(feat_q)
        if logits.shape[-2:] != out_hw:
            logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
        return logits


class NormalBranch14(nn.Module):
    """Independent 128-dim 1/4-res FPN + LiteTaskBranch14 for 3D Surface Normals."""

    def __init__(
        self,
        in_dims: Union[int, Tuple[int, int, int, int]] = (384, 384, 384, 384),
        mid_dim: int = 128,
        native_pyramid: bool = False,
    ):
        super().__init__()
        self.fpn = _PyramidFPN(in_dims=in_dims, mid_dim=mid_dim, native_pyramid=native_pyramid)
        self.head = LiteTaskBranch14(in_dim=mid_dim, head_dim=max(64, mid_dim // 2), out_channels=3)

    def forward(self, pyramid: List[torch.Tensor], out_hw: Tuple[int, int]) -> torch.Tensor:
        return self.head(self.fpn(pyramid), out_hw)


class DecoupledHighResMTLModel(nn.Module):
    """
    Unified v1.3 Decoupled MTL Architecture:
      - Pluggable backbone (defaults to RADIOViTSmall; supports variable pyramid_dims)
      - Seg + Depth: Shared 128-dim `_PyramidFPN` + two `LiteTaskBranch14(128 -> 64 -> ch)`
      - Normal: Independent 128-dim `NormalBranch14` when `decoupled_normal=True`
    """

    def __init__(
        self,
        backbone: Optional[nn.Module] = None,
        pretrained: bool = False,
        drop_path_rate: float = 0.05,
        pyramid_dims: Tuple[int, int, int, int] = (384, 384, 384, 384),
        mid_dim: int = 128,
        normal_mid_dim: int = 128,
        use_edge_refine: bool = False,
        decoupled_normal: bool = True,
        native_pyramid: Optional[bool] = None,
    ):
        super().__init__()
        if backbone is None:
            self.backbone = RADIOViTSmall(pretrained=pretrained, drop_path_rate=drop_path_rate)
            in_dims = _to_dims_tuple(pyramid_dims)
            is_native = False if native_pyramid is None else bool(native_pyramid)
        else:
            self.backbone = backbone
            if hasattr(backbone, "pyramid_dims") and tuple(pyramid_dims) == (384, 384, 384, 384):
                in_dims = _to_dims_tuple(backbone.pyramid_dims)
            else:
                in_dims = _to_dims_tuple(pyramid_dims)
            if native_pyramid is None:
                is_native = hasattr(backbone, "pyramid_dims") and in_dims != (384, 384, 384, 384)
            else:
                is_native = bool(native_pyramid)

        self.pyramid_dims = in_dims
        self.use_edge_refine = bool(use_edge_refine)
        self.decoupled_normal = bool(decoupled_normal)
        self.native_pyramid = is_native

        if self.use_edge_refine:
            self.edge_stem: Optional[RGBEdgeStem] = RGBEdgeStem(quarter_channels=32)
            self.edge_proj: Optional[nn.Module] = nn.Conv2d(32, mid_dim, kernel_size=1, bias=False)
        else:
            self.edge_stem = None
            self.edge_proj = None

        self.seg_depth_neck = _PyramidFPN(in_dims=in_dims, mid_dim=mid_dim, native_pyramid=is_native)
        head_dim = max(64, mid_dim // 2)
        self.seg_head = LiteTaskBranch14(in_dim=mid_dim, head_dim=head_dim, out_channels=13)
        self.depth_head = LiteTaskBranch14(in_dim=mid_dim, head_dim=head_dim, out_channels=1)

        if decoupled_normal:
            self.normal_branch: Optional[NormalBranch14] = NormalBranch14(
                in_dims=in_dims,
                mid_dim=normal_mid_dim,
                native_pyramid=is_native,
            )
            self.normal_head: Optional[LiteTaskBranch14] = None
        else:
            self.normal_branch = None
            self.normal_head = LiteTaskBranch14(in_dim=mid_dim, head_dim=head_dim, out_channels=3)

    def decoder_modules(self) -> List[nn.Module]:
        mods: List[nn.Module] = [self.seg_depth_neck, self.seg_head, self.depth_head]
        if self.edge_stem is not None:
            mods.append(self.edge_stem)
        if self.edge_proj is not None:
            mods.append(self.edge_proj)
        if self.normal_branch is not None:
            mods.append(self.normal_branch)
        if self.normal_head is not None:
            mods.append(self.normal_head)
        return mods

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hw = (x.shape[-2], x.shape[-1])
        pyr = self.backbone.forward_backbone(x, return_pyramid=True)["pyramid"]
        sd_feat = self.seg_depth_neck(pyr)
        if self.edge_stem is not None and self.edge_proj is not None:
            eq = self.edge_stem(x)
            if eq.shape[-2:] != sd_feat.shape[-2:]:
                eq = F.interpolate(eq, size=sd_feat.shape[-2:], mode="bilinear", align_corners=False)
            sd_feat = sd_feat + self.edge_proj(eq)

        pred_seg = self.seg_head(sd_feat, hw)
        pred_dep = self.depth_head(sd_feat, hw)
        if self.normal_branch is not None:
            pred_nrm = self.normal_branch(pyr, hw)
        else:
            assert self.normal_head is not None
            pred_nrm = self.normal_head(sd_feat, hw)
        return pred_seg, pred_dep, pred_nrm


# ---------------------------------------------------------------------------
# v1.3 Losses & 48-Permutation Depth-Normal Geo-Calibration
# ---------------------------------------------------------------------------

def seg_ce_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    dice_weight: float = 0.4,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Semantic segmentation loss: Cross-Entropy (ignore_index=-1) + multi-class Soft Dice
    computed strictly over valid pixels and classes present in the current batch.
    """
    logits_f = logits.float()
    tgt = target.squeeze(1).long() if target.ndim == 4 else target.long()
    num_classes = logits_f.shape[1]
    valid = (tgt >= 0) & (tgt < num_classes)
    if valid.sum() == 0:
        return logits_f.sum() * 0.0

    ce = F.cross_entropy(logits_f, tgt, ignore_index=-1)
    if dice_weight <= 0.0:
        return ce

    probs = F.softmax(logits_f, dim=1)
    valid_f = valid.unsqueeze(1).float()
    tgt_safe = torch.where(valid, tgt, torch.zeros_like(tgt))
    one_hot = F.one_hot(tgt_safe, num_classes=num_classes).permute(0, 3, 1, 2).float()

    probs_v = probs * valid_f
    one_hot_v = one_hot * valid_f

    dims = (0, 2, 3)
    inter = (probs_v * one_hot_v).sum(dim=dims)
    tgt_sum = one_hot_v.sum(dim=dims)
    union = probs_v.sum(dim=dims) + tgt_sum
    present = tgt_sum > 0.0
    if not present.any():
        return ce

    dice_scores = (2.0 * inter + eps) / (union + eps)
    dice_loss = 1.0 - dice_scores[present].mean()
    return ce + dice_weight * dice_loss


def depth_to_normals(
    metric_depth: torch.Tensor,
    fx: float = 518.8579,
    fy: float = 519.4696,
    perm: Tuple[int, int, int] = (0, 1, 2),
    signs: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    smooth_ksize: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert positive metric depth [B, H, W] (or [B, 1, H, W]) into perspective 3D unit normals
    [B, 3, H, W] via separable Gaussian smoothing (optional), 3D back-projection, Sobel cross
    product, channel permutation `perm`, and sign vector `signs`.
    """
    d = metric_depth.squeeze(1).float() if metric_depth.ndim == 4 else metric_depth.float()
    B, H, W = d.shape
    dev = d.device

    if smooth_ksize >= 3:
        k = int(smooth_ksize)
        if k % 2 == 0:
            k += 1
        sigma = 1.5
        coords = torch.arange(k, device=dev, dtype=torch.float32) - (k - 1) * 0.5
        g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1d = g1d / g1d.sum()
        pad = k // 2
        d4 = F.pad(d.unsqueeze(1), (pad, pad, pad, pad), mode="replicate")
        d4 = F.conv2d(d4, g1d.view(1, 1, 1, k))
        d4 = F.conv2d(d4, g1d.view(1, 1, k, 1))
        d = d4.squeeze(1)

    fx_s = fx * (float(W) / 640.0)
    fy_s = fy * (float(H) / 480.0)
    cx = float(W) * 0.5
    cy = float(H) * 0.5

    u = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, W)
    v = torch.arange(H, device=dev, dtype=torch.float32).view(1, H, 1)
    x3d = ((u - cx) / fx_s) * d
    y3d = ((v - cy) / fy_s) * d
    pts = torch.stack([x3d, y3d, d], dim=1)  # [B, 3, H, W]

    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=dev,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=dev,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 8.0

    dP_du = F.conv2d(pts, kx.repeat(3, 1, 1, 1), padding=1, groups=3)
    dP_dv = F.conv2d(pts, ky.repeat(3, 1, 1, 1), padding=1, groups=3)
    raw_n = torch.cross(dP_du, dP_dv, dim=1)

    if tuple(perm) != (0, 1, 2):
        raw_n = raw_n[:, list(perm), :, :]
    sign_vec = torch.tensor(signs, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    nrm = F.normalize(raw_n * sign_vec, dim=1, eps=1e-6)

    dz_du = dP_du[:, 2]
    dz_dv = dP_dv[:, 2]
    rel_grad = torch.sqrt(dz_du ** 2 + dz_dv ** 2 + 1e-12) / d.detach().clamp(min=0.1)
    return nrm, rel_grad


@torch.no_grad()
def calibrate_nyu_normal_signs(
    train_bank: GPUNYUv2Bank,
    fx: float = 518.8579,
    fy: float = 519.4696,
    batch_size: int = 64,
    smooth_ksize: int = 5,
    return_stats: bool = False,
) -> Union[
    Tuple[Tuple[int, int, int], Tuple[float, float, float], float],
    Tuple[Tuple[int, int, int], Tuple[float, float, float], float, Dict[str, float]],
]:
    """
    Search ALL 48 signed axis permutations (`6` permutations x `8` signs in {-1, +1}^3)
    ONCE on un-augmented GT depth (with Gaussian smoothing `smooth_ksize=5`) vs GT normals.
    Never crashes if `best_cos < 0.60`; callers inspect `best_cos` to gate consistency loss.
    """
    corr = torch.zeros((3, 3), dtype=torch.float64)
    total_pix = 0

    for start in range(0, train_bank.n, batch_size):
        end = min(start + batch_size, train_bank.n)
        deps = train_bank.depths[start:end].float()
        gt_nrms = train_bank.normals[start:end].float()
        B, H, W = deps.shape

        k_valid = max(3, smooth_ksize)
        pad_v = k_valid // 2
        valid_patch = (
            F.avg_pool2d((deps > 1e-3).float().unsqueeze(1), k_valid, stride=1, padding=pad_v).squeeze(1) > 0.999
        )
        border = torch.zeros((1, H, W), device=deps.device, dtype=torch.bool)
        margin = max(2, pad_v)
        border[:, margin:-margin, margin:-margin] = True
        valid_n = gt_nrms.norm(dim=1) > 0.5

        base_n, rel_grad = depth_to_normals(
            deps, fx=fx, fy=fy, perm=(0, 1, 2), signs=(1.0, 1.0, 1.0), smooth_ksize=smooth_ksize
        )
        valid = valid_patch & border & valid_n & (rel_grad < 0.15)
        if valid.sum() == 0:
            valid = valid_patch & border & valid_n
        if valid.sum() == 0:
            continue

        gt_unit = F.normalize(gt_nrms, dim=1, eps=1e-6)
        u = base_n.permute(0, 2, 3, 1)[valid].double()  # [N, 3]
        v = gt_unit.permute(0, 2, 3, 1)[valid].double()  # [N, 3]
        corr += (u.T @ v).cpu()
        total_pix += int(valid.sum().item())

    if total_pix == 0:
        raise RuntimeError("No valid depth/normal pixels found in train_bank during 48-perm calibration.")

    perms = list(itertools.permutations((0, 1, 2)))
    signs_list = list(itertools.product((-1.0, 1.0), repeat=3))
    all_scores: List[Tuple[Tuple[int, int, int], Tuple[float, float, float], float]] = []
    for perm in perms:
        for sg in signs_list:
            sc = (
                sg[0] * corr[perm[0], 0].item()
                + sg[1] * corr[perm[1], 1].item()
                + sg[2] * corr[perm[2], 2].item()
            ) / float(total_pix)
            all_scores.append((perm, sg, float(sc)))

    all_scores.sort(key=lambda item: item[2], reverse=True)
    best_perm, best_signs, best_cos = all_scores[0]
    top5 = {f"perm={p}_signs={s}": round(sc, 4) for p, s, sc in all_scores[:5]}

    print(
        f"[GeoCalib-48] Best perm={best_perm} signs={best_signs} | "
        f"GT cos={best_cos:.4f} (smooth_k={smooth_ksize}, {total_pix:,} px, HxW={train_bank.hw})",
        flush=True,
    )
    if return_stats:
        return best_perm, best_signs, best_cos, top5
    return best_perm, best_signs, best_cos


def depth_normal_consistency_loss(
    pred_depth_raw: torch.Tensor,
    pred_normal_raw: torch.Tensor,
    perm: Tuple[int, int, int],
    signs: Tuple[float, float, float],
    fx: float = 518.8579,
    fy: float = 519.4696,
    valid_mask: Optional[torch.Tensor] = None,
    edge_sigma: float = 0.15,
) -> torch.Tensor:
    """
    Differentiable 3D depth-to-normal cosine consistency loss at (H, W) with
    occlusion-edge attenuation (`smooth_ksize=0` on smooth network depth predictions).
    """
    pred_dep = F.softplus(pred_depth_raw).squeeze(1).float().clamp(min=1e-3)
    pred_nrm = F.normalize(pred_normal_raw.float(), dim=1, eps=1e-6)
    d2n, rel_grad = depth_to_normals(
        pred_dep, fx=fx, fy=fy, perm=perm, signs=signs, smooth_ksize=0
    )

    B, H, W = pred_dep.shape
    interior = torch.zeros((B, H, W), device=pred_dep.device, dtype=torch.bool)
    interior[:, 1:-1, 1:-1] = True
    if valid_mask is not None:
        vm = valid_mask.squeeze(1).bool() if valid_mask.ndim == 4 else valid_mask.bool()
        interior = interior & vm

    if interior.sum() < 10:
        return pred_dep.sum() * 0.0

    w_edge = torch.exp(-((rel_grad.detach() / edge_sigma).clamp(max=10.0) ** 2))
    cos = (d2n * pred_nrm).sum(dim=1).clamp(-1.0, 1.0)
    loss_map = (1.0 - cos) * w_edge
    denom = w_edge[interior].sum().clamp(min=1.0)
    return loss_map[interior].sum() / denom


# ---------------------------------------------------------------------------
# Fast v1.3 Stage-2 Trainer (Single-Level 1-Bwd GradNorm + Full torch.compile)
# ---------------------------------------------------------------------------

def _apply_channels_last_decoders(model: DecoupledHighResMTLModel) -> None:
    for mod in model.decoder_modules():
        mod.to(memory_format=torch.channels_last)


def _accumulate_normalized_pyr_grad(
    pyr_d: List[torch.Tensor],
    fused_gs: List[torch.Tensor],
    weight: float = 1.0 / 3.0,
) -> None:
    """L2-normalize single-level pyramid boundary gradients into fused_gs and reset pyr_d grads."""
    gnorm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in pyr_d if p.grad is not None) + 1e-12)
    inv_norm = 1.0 / (gnorm + 1e-6)
    for fg, p in zip(fused_gs, pyr_d):
        if p.grad is not None:
            fg.add_(p.grad.float() * inv_norm, alpha=weight)
            p.grad = None


def train_v13_mtl(
    arm_name: str,
    stage1_ckpt: Optional[str],
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    backbone: Optional[nn.Module] = None,
    pyramid_dims: Tuple[int, int, int, int] = (384, 384, 384, 384),
    use_edge_refine: bool = False,
    decoupled_normal: bool = True,
    use_dice: bool = True,
    use_geo_consist: bool = True,
    dice_weight: float = 0.4,
    geo_dep_weight: float = 0.15,
    geo_nrm_weight: float = 0.05,
    use_compile: bool = True,
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_backbone: float = 5e-5,
    seed: int = 42,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
    nyu_perm: Optional[Tuple[int, int, int]] = None,
    nyu_signs: Optional[Tuple[float, float, float]] = None,
) -> Dict:
    """
    Trains DecoupledHighResMTLModel with single-level P0_B0 1-backward GradNorm:
      - Ep 1..5  : Frozen backbone warmup
      - Ep 6..E  : Single-level L2-normalized task gradients at pyramid boundary (`pyr_d`)
                   -> 1 backward through backbone (no double-normalization scale mismatch)
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = DecoupledHighResMTLModel(
        backbone=backbone,
        pretrained=False,
        drop_path_rate=0.05,
        pyramid_dims=pyramid_dims,
        mid_dim=128,
        normal_mid_dim=128,
        use_edge_refine=use_edge_refine,
        decoupled_normal=decoupled_normal,
    ).to(device)

    if stage1_ckpt is not None:
        ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
        model.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
        print(f"[{arm_name}] Loaded Stage-1 backbone from {stage1_ckpt} (ep={ck.get('epoch')})", flush=True)

    _apply_channels_last_decoders(model)

    eff_geo_consist = bool(use_geo_consist)
    cal_cos: Optional[float] = None
    if eff_geo_consist and (nyu_perm is None or nyu_signs is None):
        nyu_perm, nyu_signs, cal_cos = calibrate_nyu_normal_signs(train_bank)
        if cal_cos < 0.60:
            print(
                f"[{arm_name}][GeoCalib][Warn] best GT cos={cal_cos:.4f} < 0.60; "
                "automatically disabling depth_normal_consistency_loss!",
                flush=True,
            )
            eff_geo_consist = False

    bb_params = list(model.backbone.parameters())
    dec_params: List[nn.Parameter] = []
    for mod in model.decoder_modules():
        dec_params.extend(list(mod.parameters()))

    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": lr_head, "weight_decay": 1e-4},
            {"params": bb_params, "lr": lr_backbone, "weight_decay": 0.05},
        ],
        fused=True,
    )

    steps_per_ep = max(1, train_bank.n // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, 3 * steps_per_ep)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    use_amp_joint = amp_dtype == torch.bfloat16

    bb_wrapper = _BackbonePyramidWrapper(model.backbone)
    bb_fn: nn.Module = torch.compile(bb_wrapper, mode="default") if use_compile else bb_wrapper
    sd_neck_fn: nn.Module = torch.compile(model.seg_depth_neck, mode="default") if use_compile else model.seg_depth_neck
    nrm_fn: Optional[nn.Module] = None
    if model.normal_branch is not None:
        nrm_fn = torch.compile(model.normal_branch, mode="default") if use_compile else model.normal_branch

    def _compute_sd_feat(pyr_in: List[torch.Tensor], imgs_in: torch.Tensor) -> torch.Tensor:
        feat = sd_neck_fn(pyr_in)
        if model.edge_stem is not None and model.edge_proj is not None:
            eq = model.edge_stem(imgs_in)
            if eq.shape[-2:] != feat.shape[-2:]:
                eq = F.interpolate(eq, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            feat = feat + model.edge_proj(eq)
        return feat

    t_start = time.time()
    t_after_warmup_compile = None
    steady_steps = 0

    for ep in range(1, epochs + 1):
        freeze_bb = ep <= 5
        model.backbone.eval() if freeze_bb else model.backbone.train()
        for mod in model.decoder_modules():
            mod.train()

        perm = torch.randperm(train_bank.n, device=device)
        ep_losses = {"seg": 0.0, "depth": 0.0, "normal": 0.0}

        if ep == 7:
            torch.cuda.synchronize()
            t_after_warmup_compile = time.time()

        for s in range(steps_per_ep):
            idx = perm[s * batch_size : (s + 1) * batch_size]
            batch = train_bank.sample_batch(idx, augment=True)
            imgs = batch["image"]
            t_seg = batch["seg"]
            t_dep = batch["depth"]
            t_nrm = batch["normal"]
            out_hw = (int(imgs.shape[-2]), int(imgs.shape[-1]))

            optimizer.zero_grad(set_to_none=True)

            if freeze_bb:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    with torch.no_grad():
                        _, p0, p1, p2, p3 = bb_fn(imgs)
                        pyr = [p0, p1, p2, p3]
                    sd_feat = _compute_sd_feat(pyr, imgs)
                    pred_seg = model.seg_head(sd_feat, out_hw)
                    pred_dep = model.depth_head(sd_feat, out_hw)
                    if nrm_fn is not None:
                        pred_nrm = nrm_fn(pyr, out_hw)
                    else:
                        assert model.normal_head is not None
                        pred_nrm = model.normal_head(sd_feat, out_hw)

                    l_seg = (
                        seg_ce_dice_loss(pred_seg, t_seg, dice_weight=dice_weight)
                        if use_dice
                        else seg_loss(pred_seg.float(), t_seg)
                    )
                    l_dep = depth_loss(pred_dep.float(), t_dep)
                    l_nrm = normal_loss(pred_nrm.float(), t_nrm)
                    tot_l = l_seg + l_dep + l_nrm

                if scaler.is_enabled():
                    scaler.scale(tot_l).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    tot_l.backward()
                    torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                    optimizer.step()
            else:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                    _, p0, p1, p2, p3 = bb_fn(imgs)
                    pyr = [p0, p1, p2, p3]

                pyr_d = [p.detach().requires_grad_(True) for p in pyr]
                fused_gs = [torch.zeros_like(p, dtype=torch.float32) for p in pyr]

                # 1. Seg pass -> unscaled grads to seg_depth_neck + seg_head; L2-normalized to pyr_d
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                    sd_feat_seg = _compute_sd_feat(pyr_d, imgs)
                    pred_seg = model.seg_head(sd_feat_seg, out_hw)
                l_seg = (
                    seg_ce_dice_loss(pred_seg, t_seg, dice_weight=dice_weight)
                    if use_dice
                    else seg_loss(pred_seg.float(), t_seg)
                )
                l_seg.backward()
                _accumulate_normalized_pyr_grad(pyr_d, fused_gs, weight=1.0 / 3.0)

                # 2. Depth pass -> unscaled grads to seg_depth_neck + depth_head; L2-normalized to pyr_d
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                    sd_feat_dep = _compute_sd_feat(pyr_d, imgs)
                    pred_dep = model.depth_head(sd_feat_dep, out_hw)
                    if eff_geo_consist:
                        with torch.no_grad():
                            pred_nrm_ref = (
                                nrm_fn(pyr_d, out_hw)
                                if nrm_fn is not None
                                else model.normal_head(sd_feat_dep, out_hw)  # type: ignore[misc]
                            )
                    else:
                        pred_nrm_ref = None
                l_dep = depth_loss(pred_dep.float(), t_dep)
                if eff_geo_consist and pred_nrm_ref is not None:
                    assert nyu_perm is not None and nyu_signs is not None
                    l_dep = l_dep + geo_dep_weight * depth_normal_consistency_loss(
                        pred_dep, pred_nrm_ref, perm=nyu_perm, signs=nyu_signs
                    )
                l_dep.backward()
                _accumulate_normalized_pyr_grad(pyr_d, fused_gs, weight=1.0 / 3.0)

                # 3. Normal pass -> independent NormalBranch14 (or shared head); L2-normalized to pyr_d
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                    if nrm_fn is not None:
                        pred_nrm = nrm_fn(pyr_d, out_hw)
                    else:
                        sd_feat_nrm = _compute_sd_feat(pyr_d, imgs)
                        assert model.normal_head is not None
                        pred_nrm = model.normal_head(sd_feat_nrm, out_hw)
                l_nrm = normal_loss(pred_nrm.float(), t_nrm)
                if eff_geo_consist:
                    assert nyu_perm is not None and nyu_signs is not None
                    l_nrm = l_nrm + geo_nrm_weight * depth_normal_consistency_loss(
                        pred_dep.detach(), pred_nrm, perm=nyu_perm, signs=nyu_signs
                    )
                l_nrm.backward()
                _accumulate_normalized_pyr_grad(pyr_d, fused_gs, weight=1.0 / 3.0)

                # 4. ONE backward pass through ViT backbone with fused normalized gradients
                torch.autograd.backward(pyr, [fg.to(p.dtype) for p, fg in zip(pyr, fused_gs)])

                torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                torch.nn.utils.clip_grad_norm_(bb_params, 2.0)
                optimizer.step()

            scheduler.step()
            if ep >= 7:
                steady_steps += 1
            ep_losses["seg"] += float(l_seg.detach().item())
            ep_losses["depth"] += float(l_dep.detach().item())
            ep_losses["normal"] += float(l_nrm.detach().item())

        if ep in (1, 10, 30, epochs):
            print(
                f"  [{arm_name}] ep {ep:02d}/{epochs} "
                f"seg={ep_losses['seg']/steps_per_ep:.3f} "
                f"dep={ep_losses['depth']/steps_per_ep:.3f} "
                f"nrm={ep_losses['normal']/steps_per_ep:.3f} "
                f"({time.time()-t_start:.1f}s)",
                flush=True,
            )

    torch.cuda.synchronize()
    total_elapsed = time.time() - t_start
    steady_ms_per_step = (
        (time.time() - t_after_warmup_compile) * 1000.0 / max(1, steady_steps)
        if t_after_warmup_compile is not None
        else 0.0
    )

    model.eval()
    tracker = NYUv2MetricTracker(num_classes=13)
    with torch.no_grad():
        for start in range(0, test_bank.n, batch_size):
            idx = torch.arange(start, min(start + batch_size, test_bank.n), device=device)
            b = test_bank.sample_batch(idx, augment=False)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                p_seg, p_dep, p_nrm = model(b["image"])
            tracker.update_seg(p_seg, b["seg"])
            tracker.update_depth(p_dep, b["depth"])
            tracker.update_normal(p_nrm, b["normal"])

    metrics = tracker.compute()
    metrics["elapsed_sec"] = round(total_elapsed, 1)
    metrics["steady_ms_per_step"] = round(steady_ms_per_step, 2)
    metrics["out_hw"] = list(train_bank.hw)
    metrics["use_edge_refine"] = bool(use_edge_refine)
    metrics["decoupled_normal"] = bool(decoupled_normal)
    metrics["use_dice"] = bool(use_dice)
    metrics["use_geo_consist"] = bool(eff_geo_consist)
    if nyu_perm is not None:
        metrics["nyu_normal_perm"] = list(nyu_perm)
    if nyu_signs is not None:
        metrics["nyu_normal_signs"] = list(nyu_signs)
    if cal_cos is not None:
        metrics["nyu_calib_cos"] = round(cal_cos, 4)

    print(f"  >>> [{arm_name}] TEST ({train_bank.hw[0]}x{train_bank.hw[1]}): {metrics}", flush=True)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_obj = {
            "arm_name": arm_name,
            "out_hw": list(train_bank.hw),
            "pyramid_dims": list(model.pyramid_dims),
            "use_edge_refine": bool(use_edge_refine),
            "decoupled_normal": bool(decoupled_normal),
            "use_dice": bool(use_dice),
            "use_geo_consist": bool(eff_geo_consist),
            "nyu_perm": list(nyu_perm) if nyu_perm is not None else None,
            "nyu_signs": list(nyu_signs) if nyu_signs is not None else None,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "backbone_state_dict": {k: v.cpu() for k, v in model.backbone.state_dict().items()},
            "metrics": metrics,
        }
        torch.save(save_obj, out_dir / "last.pt")

    return {"metrics": metrics, "model": model, "nyu_perm": nyu_perm, "nyu_signs": nyu_signs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone single-arm v1.3 NYUv2-MTL Stage 2 trainer")
    parser.add_argument("--arm", type=str, default="v13_single")
    parser.add_argument("--stage1-ckpt", type=str, required=True)
    parser.add_argument("--out-hw", type=int, nargs=2, default=[288, 384], metavar=("H", "W"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="/content/outputs_v13")
    parser.add_argument("--use-dice", action="store_true", default=True)
    parser.add_argument("--no-dice", action="store_false", dest="use_dice")
    parser.add_argument("--use-geo-consist", action="store_true", default=True)
    parser.add_argument("--no-geo-consist", action="store_false", dest="use_geo_consist")
    parser.add_argument("--edge-refine", action="store_true", default=False, dest="use_edge_refine")
    parser.add_argument("--no-edge-refine", action="store_false", dest="use_edge_refine")
    parser.add_argument("--decoupled-normal", action="store_true", default=True)
    parser.add_argument("--shared-normal", action="store_false", dest="decoupled_normal")
    parser.add_argument("--no-compile", action="store_true", default=False)
    args = parser.parse_args()

    from datasets import load_dataset
    from train_stage2 import NYUv2MTLDataset

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    hw = (int(args.out_hw[0]), int(args.out_hw[1]))

    nyu = load_dataset("tanganke/nyuv2")
    test_key = "val" if "val" in nyu else "test"
    train_ds = NYUv2MTLDataset(nyu["train"], is_train=True, out_hw=hw)
    test_ds = NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=hw)
    train_bank = GPUNYUv2Bank(train_ds.samples, device=device)
    test_bank = GPUNYUv2Bank(test_ds.samples, device=device)

    arm_dir = Path(args.out_dir) / args.arm
    res = train_v13_mtl(
        arm_name=args.arm,
        stage1_ckpt=args.stage1_ckpt,
        train_bank=train_bank,
        test_bank=test_bank,
        use_edge_refine=args.use_edge_refine,
        decoupled_normal=args.decoupled_normal,
        use_dice=args.use_dice,
        use_geo_consist=args.use_geo_consist,
        use_compile=(not args.no_compile),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        seed=args.seed,
        device=device,
        out_dir=arm_dir,
    )
    (arm_dir / "metrics.json").write_text(json.dumps(res["metrics"], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
