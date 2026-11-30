"""
Evaluation utilities for v1 (AM-RADIO + PHI-S -> ViT-Small):
  - Exact Maninis et al. (CVPR'19) Delta-m calculation (never naively averaging
    heterogeneous metrics across tasks!)
  - Per-task retention ratios & worst-task reporting
  - Params & GFLOPs profiler via PyTorch FlopCounterMode
  - Multi-task visual comparison grid builder (RGB | GT/Pred Seg | Depth | Normals | Zero-Shot)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


# Higher-is-better (+1) vs Lower-is-better (-1) metric sign registry
METRIC_SIGNS: Dict[str, int] = {
    "seg_miou": +1,
    "seg_pix_acc": +1,
    "depth_delta1": +1,
    "depth_absrel": -1,
    "depth_rmse": -1,
    "norm_mean_deg": -1,
    "norm_11_25": +1,
    "zs_pets37_top1": +1,
}


def compute_delta_m(
    student_metrics: Dict[str, float],
    ref_metrics: Dict[str, float],
    keys: Tuple[str, ...] = ("seg_miou", "depth_absrel", "norm_mean_deg"),
) -> Dict[str, float]:
    """
    Compute Maninis Delta-m (%) and per-task retention (%) against a reference arm.

    Delta-m = (1 / K) * sum_i sign_i * (M_i - M_i_ref) / M_i_ref * 100
      - Positive Delta-m means student outperforms reference.
      - Retention = M_i / M_i_ref * 100 (for +1) or M_i_ref / M_i * 100 (for -1).
    """
    rels: List[float] = []
    retentions: Dict[str, float] = {}
    for k in keys:
        if k not in student_metrics or k not in ref_metrics:
            continue
        s = float(student_metrics[k])
        r = float(ref_metrics[k])
        sign = METRIC_SIGNS[k]
        rel = sign * (s - r) / (abs(r) + 1e-12) * 100.0
        rels.append(rel)
        ret = (s / (r + 1e-12) * 100.0) if sign > 0 else (r / (s + 1e-12) * 100.0)
        retentions[f"ret_{k}"] = round(ret, 2)

    out = dict(retentions)
    if rels:
        out["delta_m_pct"] = round(sum(rels) / len(rels), 2)
        worst_k = min(retentions, key=retentions.get)
        out["worst_task"] = worst_k.replace("ret_", "")
        out["worst_retention_pct"] = retentions[worst_k]
    return out


def profile_model_flops(model: nn.Module, input_shape: Tuple[int, ...] = (1, 3, 288, 384)) -> Dict[str, float]:
    """Measure exact parameters (M) and GFLOPs using PyTorch FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode

    model_eval = model.eval()
    device = next(model_eval.parameters()).device
    x = torch.randn(*input_shape, device=device)
    params_m = sum(p.numel() for p in model_eval.parameters()) / 1e6

    gflops = -1.0
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model_eval(x)
        gflops = fc.get_total_flops() / 1e9
    except Exception as e:
        print(f"[Warn] FlopCounterMode failed: {e}", flush=True)
    return {"params_M": round(params_m, 2), "gflops": round(gflops, 2)}
