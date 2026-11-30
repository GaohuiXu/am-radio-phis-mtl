"""
Stage 2 Multi-Task Downstream Heads, LoRA Task Adapters, and NYUv2-MTL Evaluator.

Evaluates 3 aligned dense indoor perception tasks on the standard NYUv2-MTL
benchmark (tanganke/nyuv2: 795 train / 654 test, 288x384):
  1. 13-class Semantic Segmentation: mIoU (↑), Pixel Acc (↑)
  2. Monocular Metric Depth:         AbsRel (↓), delta1 (↑), RMSE (↓)  [single-scale, NO TTA]
  3. 3D Surface Normals:             Mean Angle Err deg (↓), % < 11.25 deg (↑)

Supports all experimental arms cleanly:
  - E0-init : Frozen un-distilled ViT-Small + LiteDPTHead (per task)
  - E0-st   : Full-finetuned single-task ViT-Small (1 model per task, 3x params)
  - E1      : Traditional hard-shared MTL joint training (no Stage 1 distillation)
  - E2      : Frozen Stage 1 (raw MSE, no PHI-S) backbone + LiteDPTHead
  - E3      : Frozen Stage 1 (AM-RADIO + PHI-S + dual loss) backbone + LiteDPTHead
  - E4      : E3 + Task-Specific LoRA (rank=8 on blocks 8-11) OR balanced low-LR joint finetune
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from student_radio import RADIOViTSmall


class LiteDPTHead(nn.Module):
    """
    Lightweight Multi-Scale Feature Fusion Decoder (~1.1M params) taking 4
    intermediate ViT-Small token grids [B, 384, gh, gw] from blocks [2, 5, 8, 11].
    """

    def __init__(self, in_dim: int = 384, mid_dim: int = 128, out_channels: int = 13):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, mid_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, mid_dim),
                nn.GELU(),
            )
            for _ in range(4)
        ])
        # Multi-scale spatial reassembly: 4x, 2x, 1x, 0.5x relative to patch grid (H/16, W/16)
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.same = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )

        # Top-down FPN fusion blocks
        self.fuse3 = self._conv_block(mid_dim)
        self.fuse2 = self._conv_block(mid_dim)
        self.fuse1 = self._conv_block(mid_dim)

        self.out_head = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, mid_dim // 2),
            nn.GELU(),
            nn.Conv2d(mid_dim // 2, out_channels, kernel_size=1),
        )

    @staticmethod
    def _conv_block(c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c),
            nn.GELU(),
        )

    def forward(self, pyramid: List[torch.Tensor], out_hw: Tuple[int, int]) -> torch.Tensor:
        f0 = self.up4(self.projs[0](pyramid[0]))     # ~1/4 res
        f1 = self.up2(self.projs[1](pyramid[1]))     # ~1/8 res
        f2 = self.same(self.projs[2](pyramid[2]))    # ~1/16 res
        f3 = self.down2(self.projs[3](pyramid[3]))   # ~1/32 res

        x = self.fuse3(f2 + F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse2(f1 + F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse1(f0 + F.interpolate(x, size=f0.shape[-2:], mode="bilinear", align_corners=False))
        logits = self.out_head(x)
        if logits.shape[-2:] != out_hw:
            logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
        return logits


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen Linear layer (adds <2% params per task)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.lora_a = nn.Linear(base_linear.in_features, rank, bias=False, device=dev, dtype=dt)
        self.lora_b = nn.Linear(rank, base_linear.out_features, bias=False, device=dev, dtype=dt)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def inject_lora_into_vit(student: RADIOViTSmall, blocks: Tuple[int, ...] = (8, 9, 10, 11), rank: int = 8) -> int:
    """
    Freeze entire backbone and inject trainable LoRA adapters into QKV & Proj
    layers of the top transformer blocks. Returns number of trainable LoRA params.
    """
    for p in student.parameters():
        p.requires_grad_(False)
    trainable = 0
    for idx in blocks:
        blk = student.backbone.blocks[idx]
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank, alpha=rank * 2.0)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank, alpha=rank * 2.0)
        trainable += sum(p.numel() for p in blk.attn.qkv.parameters() if p.requires_grad)
        trainable += sum(p.numel() for p in blk.attn.proj.parameters() if p.requires_grad)
    return trainable


# ---------------------------------------------------------------------------
# Task-Specific Losses & Exact Metrics (NYUv2-MTL Standard Protocol)
# ---------------------------------------------------------------------------

def seg_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """13-class semantic segmentation cross-entropy (ignore_index = -1)."""
    return F.cross_entropy(logits, target.long(), ignore_index=-1)


def depth_loss(pred_raw: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    L1 + Scale-Invariant Log + Spatial Gradient loss on valid metric depth (> 1e-3).
    Uses softplus to keep predicted metric depth strictly positive.
    """
    pred = F.softplus(pred_raw).squeeze(1)
    if target.ndim == 4:
        target = target.squeeze(1)
    valid = target > 1e-3
    if valid.sum() < 10:
        return pred.sum() * 0.0

    l1 = (pred[valid] - target[valid]).abs().mean()

    # SILog loss
    log_diff = torch.log(pred.clamp(min=1e-3)) - torch.log(target.clamp(min=1e-3))
    d = log_diff[valid]
    silog = torch.sqrt((d ** 2).mean() - 0.5 * (d.mean() ** 2) + 1e-6)

    # Spatial gradient matching loss
    gx_p = pred[:, :, 1:] - pred[:, :, :-1]
    gx_t = target[:, :, 1:] - target[:, :, :-1]
    mx = valid[:, :, 1:] & valid[:, :, :-1]
    gy_p = pred[:, 1:, :] - pred[:, :-1, :]
    gy_t = target[:, 1:, :] - target[:, :-1, :]
    my = valid[:, 1:, :] & valid[:, :-1, :]
    grad_l = (gx_p[mx] - gx_t[mx]).abs().mean() + (gy_p[my] - gy_t[my]).abs().mean()
    return l1 + 0.5 * silog + 0.25 * grad_l


def normal_loss(pred_raw: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cosine angular loss for 3D surface normals on valid pixels (||n|| > 0.5)."""
    pred = F.normalize(pred_raw, dim=1, eps=1e-6)
    valid = target.norm(dim=1) > 0.5
    if valid.sum() < 10:
        return pred.sum() * 0.0
    tgt_n = F.normalize(target, dim=1, eps=1e-6)
    cos = (pred * tgt_n).sum(dim=1)[valid].clamp(-1.0, 1.0)
    return (1.0 - cos).mean()


class NYUv2MetricTracker:
    """Accumulates exact NYUv2-MTL test metrics across all 654 test images."""

    def __init__(self, num_classes: int = 13):
        self.num_classes = num_classes
        self.conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        self.depth_absrel_sum = 0.0
        self.depth_rmse_sum = 0.0
        self.depth_d1_sum = 0.0
        self.depth_n_imgs = 0

        self.norm_angle_sum = 0.0
        self.norm_11_25_sum = 0.0
        self.norm_22_5_sum = 0.0
        self.norm_n_pix = 0

    @torch.no_grad()
    def update_seg(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits.argmax(dim=1).cpu()
        tgt = target.long().cpu()
        valid = (tgt >= 0) & (tgt < self.num_classes)
        p = pred[valid]
        t = tgt[valid]
        idx = t * self.num_classes + p
        self.conf_mat += torch.bincount(idx, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes
        )

    @torch.no_grad()
    def update_depth(self, pred_raw: torch.Tensor, target: torch.Tensor) -> None:
        pred = F.softplus(pred_raw).squeeze(1).float().cpu()
        tgt = target.squeeze(1).float().cpu() if target.ndim == 4 else target.float().cpu()
        for b in range(pred.shape[0]):
            v = tgt[b] > 1e-3
            if v.sum() == 0:
                continue
            p = pred[b][v].clamp(min=1e-3)
            t = tgt[b][v]
            self.depth_absrel_sum += float(((p - t).abs() / t).mean().item())
            self.depth_rmse_sum += float(torch.sqrt(((p - t) ** 2).mean()).item())
            ratio = torch.maximum(p / t, t / p)
            self.depth_d1_sum += float((ratio < 1.25).float().mean().item())
            self.depth_n_imgs += 1

    @torch.no_grad()
    def update_normal(self, pred_raw: torch.Tensor, target: torch.Tensor) -> None:
        pred = F.normalize(pred_raw.float(), dim=1, eps=1e-6).cpu()
        tgt = target.float().cpu()
        valid = tgt.norm(dim=1) > 0.5
        if valid.sum() == 0:
            return
        tgt_n = F.normalize(tgt, dim=1, eps=1e-6)
        cos = (pred * tgt_n).sum(dim=1)[valid].clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        deg = torch.rad2deg(torch.acos(cos))
        self.norm_angle_sum += float(deg.sum().item())
        self.norm_11_25_sum += float((deg < 11.25).sum().item())
        self.norm_22_5_sum += float((deg < 22.5).sum().item())
        self.norm_n_pix += int(deg.numel())

    def compute(self) -> Dict[str, float]:
        res: Dict[str, float] = {}
        if self.conf_mat.sum() > 0:
            tp = torch.diag(self.conf_mat).float()
            fp = self.conf_mat.sum(dim=0).float() - tp
            fn = self.conf_mat.sum(dim=1).float() - tp
            denom = tp + fp + fn
            valid_c = denom > 0
            res["seg_miou"] = float((tp[valid_c] / denom[valid_c]).mean().item() * 100.0)
            res["seg_pix_acc"] = float((tp.sum() / self.conf_mat.sum().float()).item() * 100.0)
        if self.depth_n_imgs > 0:
            res["depth_absrel"] = self.depth_absrel_sum / self.depth_n_imgs
            res["depth_rmse"] = self.depth_rmse_sum / self.depth_n_imgs
            res["depth_delta1"] = self.depth_d1_sum / self.depth_n_imgs
        if self.norm_n_pix > 0:
            res["norm_mean_deg"] = self.norm_angle_sum / self.norm_n_pix
            res["norm_11_25"] = (self.norm_11_25_sum / self.norm_n_pix) * 100.0
            res["norm_22_5"] = (self.norm_22_5_sum / self.norm_n_pix) * 100.0
        return res
