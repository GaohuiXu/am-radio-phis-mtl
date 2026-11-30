"""
Single-Checkpoint Multi-Task Inference & Visualization Demo (v1 RADIO ViT-Small).

Runs ONE forward pass of our distilled ~22M ViT-Small backbone on NYUv2 test frames
and simultaneously outputs 4 visual capabilities:
  1. 13-class Semantic Segmentation Map
  2. Monocular Metric Depth Map (meters)
  3. 3D Surface Normals Map (RGB-encoded unit vectors)
  4. Zero-Shot Open-Vocabulary Scene / Object Tags (via SigLIP Text Alignment, 0 extra training)

Saves a publication-ready side-by-side comparison PNG grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from phis import PHISParams
from stage2_mtl import LiteDPTHead, inject_lora_into_vit
from student_radio import MLPAdaptor, RADIOViTSmall


NYU13_PALETTE = np.array([
    [0, 0, 128],     # 0: bed
    [232, 88, 47],   # 1: books
    [0, 217, 0],     # 2: ceiling
    [148, 0, 240],   # 3: chair
    [222, 241, 23],  # 4: floor
    [255, 205, 205], # 5: furniture
    [0, 223, 228],   # 6: objects
    [106, 135, 204], # 7: picture
    [116, 28, 41],   # 8: sofa
    [240, 35, 235],  # 9: table
    [0, 166, 156],   # 10: tv
    [249, 139, 0],   # 11: wall
    [225, 228, 194], # 12: window
], dtype=np.uint8)


def colorize_seg(seg_hw: np.ndarray) -> np.ndarray:
    H, W = seg_hw.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    valid = (seg_hw >= 0) & (seg_hw < len(NYU13_PALETTE))
    out[valid] = NYU13_PALETTE[seg_hw[valid]]
    return out


def colorize_normal(nrm_3hw: np.ndarray) -> np.ndarray:
    n = nrm_3hw.transpose(1, 2, 0)
    norm = np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    n = n / norm
    rgb = ((n + 1.0) * 0.5).clip(0.0, 1.0)
    return (rgb * 255).astype(np.uint8)


def render_demo_grid(
    samples: List[Dict],
    out_path: str,
    title: str = "Single 22M ViT-Small (AM-RADIO + PHI-S) · One Forward Pass -> 4 Capabilities",
) -> None:
    """
    samples: list of dicts with keys:
      rgb [H,W,3], gt_seg [H,W], pred_seg [H,W], gt_dep [H,W], pred_dep [H,W],
      gt_nrm [3,H,W], pred_nrm [3,H,W], zs_tags (str)
    """
    n = len(samples)
    fig, axes = plt.subplots(n, 7, figsize=(21, 3.2 * n), dpi=150)
    if n == 1:
        axes = axes[None, :]

    col_titles = [
        "Input RGB + Zero-Shot Tags",
        "GT Semantic Seg",
        "Student Seg (22M)",
        "GT Metric Depth",
        "Student Depth (22M)",
        "GT 3D Normals",
        "Student Normals (22M)",
    ]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=11, fontweight="bold", pad=8)

    for r, s in enumerate(samples):
        axes[r, 0].imshow(s["rgb"])
        axes[r, 0].set_xlabel(s.get("zs_tags", ""), fontsize=8.5, color="#0c7c59", fontweight="bold")
        axes[r, 1].imshow(colorize_seg(s["gt_seg"]))
        axes[r, 2].imshow(colorize_seg(s["pred_seg"]))

        vmax = float(np.percentile(s["gt_dep"][s["gt_dep"] > 1e-3], 98)) if (s["gt_dep"] > 1e-3).any() else 5.0
        vmin = float(np.percentile(s["gt_dep"][s["gt_dep"] > 1e-3], 2)) if (s["gt_dep"] > 1e-3).any() else 0.5
        axes[r, 3].imshow(s["gt_dep"], cmap="plasma_r", vmin=vmin, vmax=vmax)
        axes[r, 4].imshow(s["pred_dep"], cmap="plasma_r", vmin=vmin, vmax=vmax)

        axes[r, 5].imshow(colorize_normal(s["gt_nrm"]))
        axes[r, 6].imshow(colorize_normal(s["pred_nrm"]))

        for c in range(7):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Demo] Saved multi-task visualization grid to {out_path}", flush=True)
