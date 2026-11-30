"""
Lightweight P3-P5 128-ch Anchor-Free FPN Detection Head + True Single-Pass
4-in-1 Wrapper + Path B' Shared ROI-Align 17-Keypoint Pose Head.

Design notes (locked in v2.0 plan after R2 audit):
  1. Replaces heavy 5-level 256-ch FCOSHead (~8.1M / ~47 GFLOPs @ 384x512) with
     a true lightweight P3-P5 (stride 8, 16, 32) 128-ch Anchor-Free FPN head
     (~1.28M params / ~6.8 GFLOPs @ 384x512 under 2xMACs FlopCounterMode).
  2. Regression scale thresholds scale linearly with input short side relative
     to 384px: P3 [0, 48*s], P4 [48*s, 112*s], P5 [112*s, inf], avoiding the
     800px-tuned range mismatch on 288x384 / 384x512 / 480x640 inputs.
  3. Uses FCOS v2 design: center sampling (radius=1.5*stride), centerness on
     regression tower, Focal Loss (alpha=0.25, gamma=2.0), centerness-weighted
     GIoU loss, and softplus positive distance parameterization (bf16/fp16 safe).
  4. `Shared4In1Model` shares ONE single ConvNeXt-Tiny pyramid forward pass
     across Semantic Seg + Depth + Surface Normals + Object Detection.
  5. `SharedROIAlignPoseHead` implements Path B' (strong single-model pose
     competitor): fuses shared s4/s8 pyramid -> GPU `roi_align` -> lightweight
     depthwise-separable blocks -> SimCC 1D coordinate heads (zero second backbone).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, generalized_box_iou_loss, roi_align


def _gn_groups(channels: int, target: int = 8) -> int:
    if channels % target == 0:
        return target
    return max(1, math.gcd(target, channels))


class LiteFPNAnchorFreeDetHead(nn.Module):
    """
    Lightweight P3-P5 (s8, s16, s32) 128-ch Anchor-Free FPN Detection Head.

    Consumes native 4-stage pyramid `[f0(s4), f1(s8), f2(s16), f3(s32)]` and
    builds a 3-level FPN on `(f1, f2, f3)`.
    """

    STRIDES: Tuple[int, int, int] = (8, 16, 32)
    # Reference regression boundaries calibrated for short_side = 384px
    BASE_RANGES_384: Tuple[Tuple[float, float], ...] = (
        (0.0, 48.0),
        (48.0, 112.0),
        (112.0, 1e8),
    )

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (192, 384, 768),
        feat_channels: int = 128,
        num_classes: int = 80,
        num_convs: int = 2,
        center_sampling_radius: float = 1.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.in_channels = tuple(int(c) for c in in_channels)
        self.feat_channels = int(feat_channels)
        self.num_classes = int(num_classes)
        self.num_convs = int(num_convs)
        self.center_sampling_radius = float(center_sampling_radius)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)

        gn = _gn_groups(self.feat_channels, 8)
        self.lat_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, self.feat_channels, kernel_size=1, bias=False),
                nn.GroupNorm(gn, self.feat_channels),
                nn.SiLU(inplace=True),
            )
            for c in self.in_channels
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.feat_channels, self.feat_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(gn, self.feat_channels),
                nn.SiLU(inplace=True),
            )
            for _ in self.in_channels
        ])

        cls_layers: List[nn.Module] = []
        reg_layers: List[nn.Module] = []
        for _ in range(self.num_convs):
            cls_layers.extend([
                nn.Conv2d(self.feat_channels, self.feat_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(gn, self.feat_channels),
                nn.SiLU(inplace=True),
            ])
            reg_layers.extend([
                nn.Conv2d(self.feat_channels, self.feat_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(gn, self.feat_channels),
                nn.SiLU(inplace=True),
            ])
        self.cls_tower = nn.Sequential(*cls_layers)
        self.reg_tower = nn.Sequential(*reg_layers)

        self.cls_logits = nn.Conv2d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        self.bbox_reg = nn.Conv2d(self.feat_channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(self.feat_channels, 1, kernel_size=3, padding=1)
        self.reg_scales = nn.Parameter(torch.ones(len(self.STRIDES), dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Focal loss prior probability pi = 0.01 -> b = -log((1 - pi) / pi)
        prior_prob = 0.01
        bias_value = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_value)

    def forward(
        self, pyramid: Sequence[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        Args:
            pyramid: either 4-stage [f0(s4), f1(s8), f2(s16), f3(s32)] or 3-stage [f1, f2, f3].
        Returns:
            (cls_outs, reg_outs, ctr_outs) — each a list of 3 tensors for P3, P4, P5.
            reg_outs are strictly positive (l, t, r, b) distances in input pixels.
        """
        feats = list(pyramid[-3:]) if len(pyramid) == 4 else list(pyramid)
        assert len(feats) == 3, f"Expected 3 or 4 pyramid tensors, got {len(pyramid)}"

        lat = [conv(f) for conv, f in zip(self.lat_convs, feats)]
        # Top-down FPN fusion: P5 -> P4 -> P3
        p5 = lat[2]
        p4 = lat[1] + F.interpolate(p5, size=lat[1].shape[-2:], mode="nearest")
        p3 = lat[0] + F.interpolate(p4, size=lat[0].shape[-2:], mode="nearest")
        fpn_feats = [self.fpn_convs[0](p3), self.fpn_convs[1](p4), self.fpn_convs[2](p5)]

        cls_outs: List[torch.Tensor] = []
        reg_outs: List[torch.Tensor] = []
        ctr_outs: List[torch.Tensor] = []

        for lvl, feat in enumerate(fpn_feats):
            c_feat = self.cls_tower(feat)
            r_feat = self.reg_tower(feat)
            cls_outs.append(self.cls_logits(c_feat))
            ctr_outs.append(self.centerness(r_feat))
            scale = self.reg_scales[lvl].abs().clamp(min=0.1)
            # Softplus positive distance scaled by stride (numerically safe in bf16/fp16)
            reg_dist = F.softplus(self.bbox_reg(r_feat)) * (scale * float(self.STRIDES[lvl]))
            reg_outs.append(reg_dist)

        return cls_outs, reg_outs, ctr_outs

    @staticmethod
    def _compute_locations(
        cls_outs: List[torch.Tensor],
        img_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build stacked (x, y) pixel centers, strides, and short-side-scaled size ranges."""
        device = cls_outs[0].device
        short_side = float(min(img_hw[0], img_hw[1]))
        ratio = short_side / 384.0

        all_pts: List[torch.Tensor] = []
        all_strides: List[torch.Tensor] = []
        all_ranges: List[torch.Tensor] = []

        for lvl, (feat, stride, (rmin, rmax)) in enumerate(
            zip(cls_outs, LiteFPNAnchorFreeDetHead.STRIDES, LiteFPNAnchorFreeDetHead.BASE_RANGES_384)
        ):
            _, _, fh, fw = feat.shape
            xs = (torch.arange(fw, device=device, dtype=torch.float32) + 0.5) * float(stride)
            ys = (torch.arange(fh, device=device, dtype=torch.float32) + 0.5) * float(stride)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            pts = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # [L_i, 2]
            n_pts = pts.shape[0]
            all_pts.append(pts)
            all_strides.append(torch.full((n_pts,), float(stride), device=device, dtype=torch.float32))
            lo = rmin * ratio
            hi = rmax * ratio if rmax < 1e7 else 1e8
            rng = torch.tensor([lo, hi], device=device, dtype=torch.float32).unsqueeze(0).expand(n_pts, 2)
            all_ranges.append(rng)

        return torch.cat(all_pts, dim=0), torch.cat(all_strides, dim=0), torch.cat(all_ranges, dim=0)

    def compute_loss(
        self,
        cls_outs: List[torch.Tensor],
        reg_outs: List[torch.Tensor],
        ctr_outs: List[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        img_hw: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        """Compute FCOS v2 Focal + Centerness-Weighted GIoU + Centerness BCE losses."""
        B = cls_outs[0].shape[0]
        device = cls_outs[0].device

        pts, strides, ranges = self._compute_locations(cls_outs, img_hw)
        L = pts.shape[0]
        px = pts[:, 0].unsqueeze(1)  # [L, 1]
        py = pts[:, 1].unsqueeze(1)  # [L, 1]

        # Flatten predictions across levels to [B, L, C] in float32 for exact loss stability
        cls_flat = torch.cat(
            [c.permute(0, 2, 3, 1).reshape(B, -1, self.num_classes) for c in cls_outs], dim=1
        ).float()
        reg_flat = torch.cat(
            [r.permute(0, 2, 3, 1).reshape(B, -1, 4) for r in reg_outs], dim=1
        ).float()
        ctr_flat = torch.cat(
            [t.permute(0, 2, 3, 1).reshape(B, -1) for t in ctr_outs], dim=1
        ).float()

        cls_targets = torch.zeros((B, L, self.num_classes), device=device, dtype=torch.float32)
        pos_masks: List[torch.Tensor] = []
        pos_pred_boxes: List[torch.Tensor] = []
        pos_gt_boxes: List[torch.Tensor] = []
        pos_pred_ctr: List[torch.Tensor] = []
        pos_gt_ctr: List[torch.Tensor] = []

        for b in range(B):
            boxes = targets[b]["boxes"].to(device=device, dtype=torch.float32)
            labels = targets[b]["labels"].to(device=device, dtype=torch.long)
            if boxes.numel() == 0:
                pos_masks.append(torch.zeros(L, device=device, dtype=torch.bool))
                continue

            # Filter degenerate boxes
            wh = boxes[:, 2:4] - boxes[:, 0:2]
            valid = (wh[:, 0] > 1.0) & (wh[:, 1] > 1.0)
            boxes = boxes[valid]
            labels = labels[valid]
            if boxes.numel() == 0:
                pos_masks.append(torch.zeros(L, device=device, dtype=torch.bool))
                continue

            # Distances [L, M]
            l_dist = px - boxes[:, 0].unsqueeze(0)
            t_dist = py - boxes[:, 1].unsqueeze(0)
            r_dist = boxes[:, 2].unsqueeze(0) - px
            b_dist = boxes[:, 3].unsqueeze(0) - py
            ltrb = torch.stack([l_dist, t_dist, r_dist, b_dist], dim=-1)  # [L, M, 4]

            in_box = ltrb.min(dim=-1).values > 0.0

            # Center sampling box intersected with GT box
            cx = 0.5 * (boxes[:, 0] + boxes[:, 2]).unsqueeze(0)
            cy = 0.5 * (boxes[:, 1] + boxes[:, 3]).unsqueeze(0)
            rad = (self.center_sampling_radius * strides).unsqueeze(1)
            x1_c = torch.maximum(boxes[:, 0].unsqueeze(0), cx - rad)
            y1_c = torch.maximum(boxes[:, 1].unsqueeze(0), cy - rad)
            x2_c = torch.minimum(boxes[:, 2].unsqueeze(0), cx + rad)
            y2_c = torch.minimum(boxes[:, 3].unsqueeze(0), cy + rad)
            in_center = (px > x1_c) & (px < x2_c) & (py > y1_c) & (py < y2_c)

            max_d = ltrb.max(dim=-1).values
            in_range = (max_d >= ranges[:, 0:1]) & (max_d <= ranges[:, 1:2])

            elig = in_box & in_center & in_range  # [L, M]
            areas = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).unsqueeze(0).expand(L, -1)
            areas_masked = torch.where(elig, areas, torch.full_like(areas, 1e12))
            min_area, matched_idx = areas_masked.min(dim=1)
            pos = min_area < 1e11
            pos_masks.append(pos)

            if pos.any():
                p_idx = torch.nonzero(pos, as_tuple=False).squeeze(1)
                m_idx = matched_idx[p_idx]
                cls_targets[b, p_idx, labels[m_idx]] = 1.0

                matched_ltrb = ltrb[p_idx, m_idx]  # [P, 4]
                lr_min = torch.minimum(matched_ltrb[:, 0], matched_ltrb[:, 2])
                lr_max = torch.maximum(matched_ltrb[:, 0], matched_ltrb[:, 2]).clamp(min=1e-6)
                tb_min = torch.minimum(matched_ltrb[:, 1], matched_ltrb[:, 3])
                tb_max = torch.maximum(matched_ltrb[:, 1], matched_ltrb[:, 3]).clamp(min=1e-6)
                gt_ctr = torch.sqrt((lr_min / lr_max) * (tb_min / tb_max)).clamp(min=0.0, max=1.0)

                p_pts = pts[p_idx]
                p_reg = reg_flat[b, p_idx]
                pred_xyxy = torch.stack([
                    p_pts[:, 0] - p_reg[:, 0],
                    p_pts[:, 1] - p_reg[:, 1],
                    p_pts[:, 0] + p_reg[:, 2],
                    p_pts[:, 1] + p_reg[:, 3],
                ], dim=-1)
                pos_pred_boxes.append(pred_xyxy)
                pos_gt_boxes.append(boxes[m_idx])
                pos_pred_ctr.append(ctr_flat[b, p_idx])
                pos_gt_ctr.append(gt_ctr)

        num_pos = float(sum(int(m.sum().item()) for m in pos_masks))
        norm = max(1.0, num_pos)

        # Sigmoid Focal Loss
        prob = torch.sigmoid(cls_flat)
        bce = F.binary_cross_entropy_with_logits(cls_flat, cls_targets, reduction="none")
        p_t = prob * cls_targets + (1.0 - prob) * (1.0 - cls_targets)
        alpha_t = self.focal_alpha * cls_targets + (1.0 - self.focal_alpha) * (1.0 - cls_targets)
        loss_cls = (alpha_t * ((1.0 - p_t).clamp(min=0.0) ** self.focal_gamma) * bce).sum() / norm

        if pos_pred_boxes:
            all_pred_b = torch.cat(pos_pred_boxes, dim=0)
            all_gt_b = torch.cat(pos_gt_boxes, dim=0)
            all_pred_c = torch.cat(pos_pred_ctr, dim=0)
            all_gt_c = torch.cat(pos_gt_ctr, dim=0)

            giou = generalized_box_iou_loss(all_pred_b, all_gt_b, reduction="none")
            ctr_denom = all_gt_c.sum().clamp(min=1e-4)
            loss_box = (giou * all_gt_c).sum() / ctr_denom
            loss_ctr = F.binary_cross_entropy_with_logits(all_pred_c, all_gt_c, reduction="sum") / norm
        else:
            zero = cls_flat.sum() * 0.0
            loss_box = zero
            loss_ctr = zero

        total = loss_cls + loss_box + loss_ctr
        return {
            "loss_total": total,
            "loss_cls": loss_cls.detach(),
            "loss_box": loss_box.detach(),
            "loss_ctr": loss_ctr.detach(),
            "num_pos": torch.tensor(num_pos, device=device),
        }

    @torch.no_grad()
    def decode_predictions(
        self,
        cls_outs: List[torch.Tensor],
        reg_outs: List[torch.Tensor],
        ctr_outs: List[torch.Tensor],
        img_hw: Tuple[int, int],
        score_thresh: float = 0.05,
        nms_iou_thresh: float = 0.6,
        pre_nms_topk: int = 1000,
        max_dets: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        """Decode multi-level anchor-free outputs into per-image boxes/scores/labels."""
        B = cls_outs[0].shape[0]
        H, W = img_hw
        pts, _, _ = self._compute_locations(cls_outs, img_hw)
        lvl_lens = [c.shape[2] * c.shape[3] for c in cls_outs]
        pts_per_lvl = torch.split(pts, lvl_lens, dim=0)

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(B):
            b_boxes: List[torch.Tensor] = []
            b_scores: List[torch.Tensor] = []
            b_labels: List[torch.Tensor] = []

            for c_lvl, r_lvl, t_lvl, l_pts in zip(cls_outs, reg_outs, ctr_outs, pts_per_lvl):
                cls_prob = c_lvl[b].permute(1, 2, 0).reshape(-1, self.num_classes).float().sigmoid()
                ctr_prob = t_lvl[b].permute(1, 2, 0).reshape(-1, 1).float().sigmoid()
                scores = torch.sqrt(cls_prob * ctr_prob)  # [L_i, C]
                reg = r_lvl[b].permute(1, 2, 0).reshape(-1, 4).float()

                keep = scores > score_thresh
                if not keep.any():
                    continue
                loc_idx, cls_idx = torch.nonzero(keep, as_tuple=True)
                sc = scores[loc_idx, cls_idx]
                if sc.numel() > pre_nms_topk:
                    sc, top_i = sc.topk(pre_nms_topk)
                    loc_idx = loc_idx[top_i]
                    cls_idx = cls_idx[top_i]

                sel_pts = l_pts[loc_idx]
                sel_reg = reg[loc_idx]
                boxes = torch.stack([
                    (sel_pts[:, 0] - sel_reg[:, 0]).clamp(0.0, float(W)),
                    (sel_pts[:, 1] - sel_reg[:, 1]).clamp(0.0, float(H)),
                    (sel_pts[:, 0] + sel_reg[:, 2]).clamp(0.0, float(W)),
                    (sel_pts[:, 1] + sel_reg[:, 3]).clamp(0.0, float(H)),
                ], dim=-1)
                b_boxes.append(boxes)
                b_scores.append(sc)
                b_labels.append(cls_idx)

            if not b_boxes:
                dev = cls_outs[0].device
                results.append({
                    "boxes": torch.zeros((0, 4), device=dev, dtype=torch.float32),
                    "scores": torch.zeros((0,), device=dev, dtype=torch.float32),
                    "labels": torch.zeros((0,), device=dev, dtype=torch.long),
                })
                continue

            boxes_all = torch.cat(b_boxes, dim=0)
            scores_all = torch.cat(b_scores, dim=0)
            labels_all = torch.cat(b_labels, dim=0)

            keep_nms = batched_nms(boxes_all, scores_all, labels_all, nms_iou_thresh)
            keep_nms = keep_nms[:max_dets]
            results.append({
                "boxes": boxes_all[keep_nms],
                "scores": scores_all[keep_nms],
                "labels": labels_all[keep_nms],
            })
        return results


class LiteFCOSDetector(nn.Module):
    """ConvNeXt-Tiny backbone + LiteFPNAnchorFreeDetHead wrapper."""

    def __init__(
        self,
        backbone: nn.Module,
        det_head: Optional[LiteFPNAnchorFreeDetHead] = None,
        num_classes: int = 80,
        feat_channels: int = 128,
        num_convs: int = 2,
    ):
        super().__init__()
        self.backbone = backbone
        pdims = getattr(backbone, "pyramid_dims", (96, 192, 384, 768))
        self.det_head = (
            det_head
            if det_head is not None
            else LiteFPNAnchorFreeDetHead(
                in_channels=(pdims[1], pdims[2], pdims[3]),
                feat_channels=feat_channels,
                num_classes=num_classes,
                num_convs=num_convs,
            )
        )

    def forward_pyramid(self, x: torch.Tensor) -> List[torch.Tensor]:
        out = self.backbone.forward_backbone(x, return_pyramid=True, only_pyramid=True)
        return out["pyramid"]  # type: ignore[return-value]

    def forward(
        self,
        x: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        pyr = self.forward_pyramid(x)
        cls_outs, reg_outs, ctr_outs = self.det_head(pyr)
        if targets is not None:
            return self.det_head.compute_loss(cls_outs, reg_outs, ctr_outs, targets, x.shape[-2:])
        return cls_outs, reg_outs, ctr_outs


class Shared4In1Model(nn.Module):
    """
    True Single-Pass 4-in-1 Heavy Base:
      ONE ConvNeXt-Tiny forward -> Semantic Seg + Depth + Surface Normal + Object Detection.
    """

    def __init__(
        self,
        mtl_model: nn.Module,
        det_head: Optional[LiteFPNAnchorFreeDetHead] = None,
        num_classes: int = 80,
        det_channels: int = 128,
        det_convs: int = 2,
    ):
        super().__init__()
        self.mtl = mtl_model
        pdims = self.mtl.backbone.pyramid_dims
        self.det_head = (
            det_head
            if det_head is not None
            else LiteFPNAnchorFreeDetHead(
                in_channels=(pdims[1], pdims[2], pdims[3]),
                feat_channels=det_channels,
                num_classes=num_classes,
                num_convs=det_convs,
            )
        )

    @property
    def backbone(self):
        return self.mtl.backbone

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]]:
        pyr = self.mtl.forward_pyramid(x)
        seg, depth, normal = self.mtl.decode_from_pyramid(pyr, x, x.shape[-2:])
        det = self.det_head(pyr)
        return seg, depth, normal, det


class _DWResBlock(nn.Module):
    """Lightweight depthwise-separable residual block for Path B' ROI-Align pose head."""

    def __init__(self, channels: int = 128, kernel_size: int = 5):
        super().__init__()
        gn = _gn_groups(channels, 8)
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=channels, bias=False),
            nn.GroupNorm(gn, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn, channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SharedROIAlignPoseHead(nn.Module):
    """
    Path B' Strong Single-Model Pose Competitor (zero second backbone):
      - Fuses shared ConvNeXt-Tiny `f0(s4, 96)` + upsampled `f1(s8, 192)` into
        a 128-ch stride-4 pose feature map ONCE per frame.
      - Extracts per-person crops via GPU `roi_align` at `(32, 24)` (`spatial_scale=0.25`).
      - Refines with 3x depthwise-separable residual blocks + SimCC 1D x/y heads
        for 17 COCO keypoints (`simcc_x: [N, 17, 96]`, `simcc_y: [N, 17, 128]`).
    """

    def __init__(
        self,
        s4_dim: int = 96,
        s8_dim: int = 192,
        pose_dim: int = 128,
        num_keypoints: int = 17,
        roi_hw: Tuple[int, int] = (32, 24),
        simcc_split: int = 4,
    ):
        super().__init__()
        self.pose_dim = int(pose_dim)
        self.num_keypoints = int(num_keypoints)
        self.roi_hw = (int(roi_hw[0]), int(roi_hw[1]))
        self.simcc_w = self.roi_hw[1] * simcc_split  # 24 * 4 = 96
        self.simcc_h = self.roi_hw[0] * simcc_split  # 32 * 4 = 128

        gn = _gn_groups(self.pose_dim, 8)
        self.proj_s4 = nn.Sequential(
            nn.Conv2d(s4_dim, self.pose_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.pose_dim),
            nn.SiLU(inplace=True),
        )
        self.proj_s8 = nn.Sequential(
            nn.Conv2d(s8_dim, self.pose_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.pose_dim),
            nn.SiLU(inplace=True),
        )
        self.fuse_s4 = nn.Sequential(
            nn.Conv2d(self.pose_dim, self.pose_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn, self.pose_dim),
            nn.SiLU(inplace=True),
        )
        self.roi_blocks = nn.Sequential(
            _DWResBlock(self.pose_dim, kernel_size=5),
            _DWResBlock(self.pose_dim, kernel_size=5),
            _DWResBlock(self.pose_dim, kernel_size=5),
        )
        self.kpt_conv = nn.Conv2d(self.pose_dim, self.num_keypoints, kernel_size=1)
        self.mlp_x = nn.Linear(self.roi_hw[1], self.simcc_w)
        self.mlp_y = nn.Linear(self.roi_hw[0], self.simcc_h)

    def build_pose_map(self, pyramid: Sequence[torch.Tensor]) -> torch.Tensor:
        f0, f1 = pyramid[0], pyramid[1]
        p0 = self.proj_s4(f0)
        p1 = F.interpolate(self.proj_s8(f1), size=f0.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse_s4(p0 + p1)

    def forward_rois(
        self,
        pose_map: torch.Tensor,
        rois: torch.Tensor,
        return_heatmap: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Args:
            pose_map: [B, pose_dim, H/4, W/4]
            rois: [N, 5] tensor of (batch_idx, x1, y1, x2, y2) in input-image pixels.
            return_heatmap: if True, also return 2D spatial logits `kpt_map [N, K, H_roi, W_roi]`
                for auxiliary training supervision (zero inference parameter/FLOP overhead).
        Returns:
            (simcc_x [N, 17, simcc_w], simcc_y [N, 17, simcc_h]) or
            (simcc_x, simcc_y, kpt_map) when return_heatmap=True.
        """
        if rois.shape[0] == 0:
            dev = pose_map.device
            dt = pose_map.dtype
            sx = torch.zeros((0, self.num_keypoints, self.simcc_w), device=dev, dtype=dt)
            sy = torch.zeros((0, self.num_keypoints, self.simcc_h), device=dev, dtype=dt)
            if return_heatmap:
                hm = torch.zeros((0, self.num_keypoints, self.roi_hw[0], self.roi_hw[1]), device=dev, dtype=dt)
                return sx, sy, hm
            return sx, sy
        # roi_align requires matching dtype with pose_map
        pooled = roi_align(
            pose_map,
            rois.to(dtype=pose_map.dtype),
            output_size=self.roi_hw,
            spatial_scale=0.25,
            sampling_ratio=2,
            aligned=True,
        )
        feat = self.roi_blocks(pooled)
        kpt_map = self.kpt_conv(feat)  # [N, K, H_roi, W_roi]
        feat_x = kpt_map.mean(dim=2)   # [N, K, W_roi]
        feat_y = kpt_map.mean(dim=3)   # [N, K, H_roi]
        sx, sy = self.mlp_x(feat_x), self.mlp_y(feat_y)
        if return_heatmap:
            return sx, sy, kpt_map
        return sx, sy

    def forward(
        self,
        pyramid: Sequence[torch.Tensor],
        rois: torch.Tensor,
        return_heatmap: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        pose_map = self.build_pose_map(pyramid)
        return self.forward_rois(pose_map, rois, return_heatmap=return_heatmap)


def run_det_head_unit_test(device: str = "cpu") -> Dict:
    """
    Self-contained unit test for LiteFPNAnchorFreeDetHead + SharedROIAlignPoseHead:
      - Verifies forward, FCOS v2 loss, backward gradients, and NMS decode
      - Verifies exact 2xMACs GFLOPs (FlopCounterMode) across 288x384 / 384x512 / 480x640
    """
    from torch.utils.flop_counter import FlopCounterMode

    torch.manual_seed(42)
    head = LiteFPNAnchorFreeDetHead(
        in_channels=(192, 384, 768), feat_channels=128, num_classes=80, num_convs=2
    ).to(device)
    params_m = sum(p.numel() for p in head.parameters()) / 1e6

    flops_by_res: Dict[str, float] = {}
    for hw in ((288, 384), (384, 512), (480, 640)):
        H, W = hw
        pyr = [
            torch.randn(1, 96, H // 4, W // 4, device=device),
            torch.randn(1, 192, H // 8, W // 8, device=device),
            torch.randn(1, 384, H // 16, W // 16, device=device),
            torch.randn(1, 768, H // 32, W // 32, device=device),
        ]
        head.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            cls_o, reg_o, ctr_o = head(pyr)
        flops_by_res[f"{H}x{W}"] = round(fc.get_total_flops() / 1e9, 3)

    # Loss + backward + decode check at 384x512
    H, W = 384, 512
    head.train()
    pyr_b2 = [
        torch.randn(2, 96, H // 4, W // 4, device=device, requires_grad=True),
        torch.randn(2, 192, H // 8, W // 8, device=device, requires_grad=True),
        torch.randn(2, 384, H // 16, W // 16, device=device, requires_grad=True),
        torch.randn(2, 768, H // 32, W // 32, device=device, requires_grad=True),
    ]
    targets = [
        {
            "boxes": torch.tensor([[30.0, 40.0, 120.0, 200.0], [200.0, 80.0, 450.0, 340.0]], device=device),
            "labels": torch.tensor([0, 2], device=device),
        },
        {
            "boxes": torch.tensor([[10.0, 10.0, 45.0, 50.0]], device=device),
            "labels": torch.tensor([5], device=device),
        },
    ]
    cls_o, reg_o, ctr_o = head(pyr_b2)
    losses = head.compute_loss(cls_o, reg_o, ctr_o, targets, (H, W))
    assert torch.isfinite(losses["loss_total"]), f"Non-finite det loss: {losses}"
    assert float(losses["num_pos"].item()) > 0, "Zero positive locations assigned!"
    losses["loss_total"].backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert grad_ok, "Missing or non-finite gradients in LiteFPNAnchorFreeDetHead!"

    head.eval()
    dets = head.decode_predictions(cls_o, reg_o, ctr_o, (H, W), score_thresh=0.01)
    assert len(dets) == 2

    # SharedROIAlignPoseHead unit test (Path B')
    pose_head = SharedROIAlignPoseHead().to(device).eval()
    pose_params_m = sum(p.numel() for p in pose_head.parameters()) / 1e6
    rois_4 = torch.tensor(
        [
            [0.0, 20.0, 30.0, 140.0, 300.0],
            [0.0, 150.0, 50.0, 260.0, 320.0],
            [0.0, 280.0, 40.0, 390.0, 340.0],
            [0.0, 400.0, 60.0, 500.0, 350.0],
        ],
        device=device,
    )
    pyr_1 = [t[:1].detach() for t in pyr_b2]
    with torch.no_grad(), FlopCounterMode(display=False) as fc_p:
        sx, sy = pose_head(pyr_1, rois_4)
    assert sx.shape == (4, 17, 96) and sy.shape == (4, 17, 128)
    pose_flops_n4 = round(fc_p.get_total_flops() / 1e9, 3)

    return {
        "passed": True,
        "det_head_params_M": round(params_m, 3),
        "det_head_gflops_2xmacs": flops_by_res,
        "loss_total": round(float(losses["loss_total"].item()), 4),
        "num_pos_assigned": int(losses["num_pos"].item()),
        "pose_head_params_M": round(pose_params_m, 3),
        "pose_head_gflops_384x512_N4": pose_flops_n4,
    }


if __name__ == "__main__":
    import json
    res = run_det_head_unit_test(device="cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps(res, indent=2))
