"""
Phase 2 v1.3 Master Stage-2 Ablation, Profiling, Zero-Shot & High-Res Demo Runner.

Executes the strict single-variable v1.3 ablation suite (compatible with BOTH v1 E3
and v1.2 Stage-1 checkpoints):

  Canonical 288x384 Main Table (apples-to-apples with v1 & Phase 0):
    1. v13_arch_288x384      : SegDepthEdgeNeck + NormalEdgeBranch (independent), standard v1 losses
    2. v13_arch_loss_288x384 : + seg_ce_dice_loss + sign-calibrated depth_normal_consistency_loss

  Separate High-Resolution 384x512 Table (NEVER mixed into 288x384 main table!):
    3. v13_full_384x512      : Upgraded v1.3 arch + upgraded losses at 384x512

Also measures:
  - Exact Params (M) & GFLOPs (FlopCounterMode) at both 288x384 and 384x512
  - Eager FP32 / Eager FP16 / torch.compile(reduce-overhead) FP16 latency at B=1 and B=16
  - Zero-Shot preservation on CIFAR-10 (1k) & Oxford-IIIT Pet (1k) via DualZeroShotEvaluator
  - Maninis Delta-m vs E0_st_full_ft (60.39 / 0.1425 / 20.00)
  - High-res 4-capability Demo PNG (demo_v13_384x512_<tag>.png) on NYUv2 test indices [0, 150, 320, 500]
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from demo_visualize import render_demo_grid
from eval_utils import compute_delta_m, profile_model_flops
from phase0_fast_mtl import GPUNYUv2Bank, IndependentHeadsMTLModel
from run_phase0 import DualZeroShotEvaluator, _time_cuda_fn
from stage2_v13 import (
    DecoupledHighResMTLModel,
    calibrate_nyu_normal_signs,
    train_v13_mtl,
)
from student_radio import RADIOViTSmall
from train_stage2 import NYUv2MTLDataset


# Exact v1 baselines from v1_runs/stage2_all/stage2_master_summary.json (288x384, single-scale, no TTA)
V1_E0_ST_FULL_FT = {
    "seg_miou": 60.38699746131897,
    "depth_absrel": 0.1424528473378686,
    "norm_mean_deg": 19.997107821006765,
}
V1_E4_JOINT_BAL = {
    "seg_miou": 60.39794087409973,
    "depth_absrel": 0.13373346598277763,
    "norm_mean_deg": 20.258436849212178,
}


def _reset_compiler_caches() -> None:
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "reset"):
        try:
            torch.compiler.reset()
        except Exception:
            pass
    elif hasattr(torch, "_dynamo"):
        try:
            torch._dynamo.reset()
        except Exception:
            pass


@torch.no_grad()
def benchmark_v13_latency(
    model: nn.Module,
    hw: Tuple[int, int],
    device: str = "cuda",
    allow_compile: bool = True,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Benchmarks Eager FP32, Eager FP16, and torch.compile(reduce-overhead) FP16 at B=1 and B=16."""
    _reset_compiler_caches()
    H, W = hw
    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    model_eval = copy.deepcopy(model).to(device).eval()
    for bs in (1, 16):
        key_b = f"B{bs}"
        res_b: Dict[str, Dict[str, float]] = {}
        x_fp32 = torch.rand(bs, 3, H, W, device=device, dtype=torch.float32)

        ms_fp32 = _time_cuda_fn(lambda: model_eval(x_fp32), warmup=20, iters=80)
        res_b["eager_fp32"] = {
            "ms_per_batch": round(ms_fp32, 3),
            "ms_per_img": round(ms_fp32 / bs, 3),
            "fps": round(1000.0 * bs / ms_fp32, 1),
        }

        mod_fp16 = copy.deepcopy(model_eval).half().to(device).eval()
        x_fp16 = x_fp32.half()
        ms_fp16 = _time_cuda_fn(lambda: mod_fp16(x_fp16), warmup=20, iters=80)
        res_b["eager_fp16"] = {
            "ms_per_batch": round(ms_fp16, 3),
            "ms_per_img": round(ms_fp16 / bs, 3),
            "fps": round(1000.0 * bs / ms_fp16, 1),
        }

        if allow_compile:
            try:
                comp_fp16 = torch.compile(mod_fp16, mode="reduce-overhead")
                ms_comp = _time_cuda_fn(lambda: comp_fp16(x_fp16), warmup=20, iters=100)
                res_b["compile_fp16"] = {
                    "ms_per_batch": round(ms_comp, 3),
                    "ms_per_img": round(ms_comp / bs, 3),
                    "fps": round(1000.0 * bs / ms_comp, 1),
                }
                del comp_fp16
            except Exception as e:
                res_b["compile_fp16"] = {"error": str(e)}

        del mod_fp16, x_fp32, x_fp16
        _reset_compiler_caches()
        torch.cuda.empty_cache()
        results[key_b] = res_b

    del model_eval
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def render_v13_demo(
    model: DecoupledHighResMTLModel,
    test_ds: NYUv2MTLDataset,
    zs_eval: Optional[DualZeroShotEvaluator],
    out_png: Path,
    tag: str,
    device: str = "cuda",
) -> List[str]:
    """Renders 4-capability Demo PNG on fixed NYUv2 test indices [0, 150, 320, 500]."""
    demo_indices = [0, 150, 320, 500]
    demo_imgs_01 = [test_ds[i]["image"] for i in demo_indices]
    if zs_eval is not None:
        zs_tags = zs_eval.predict_indoor_tags(model.backbone, demo_imgs_01)
    else:
        zs_tags = ["ZS: (skipped)"] * len(demo_indices)

    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    model.eval()

    samples = []
    for idx, ztag in zip(demo_indices, zs_tags):
        item = test_ds[idx]
        x = item["image"].unsqueeze(0).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            p_seg, p_dep, p_nrm = model(x)
        samples.append({
            "rgb": item["image"].permute(1, 2, 0).numpy(),
            "gt_seg": item["seg"].numpy(),
            "pred_seg": p_seg.argmax(dim=1)[0].cpu().numpy(),
            "gt_dep": item["depth"].numpy(),
            "pred_dep": F.softplus(p_dep.float())[0, 0].cpu().numpy(),
            "gt_nrm": item["normal"].numpy(),
            "pred_nrm": F.normalize(p_nrm.float(), dim=1)[0].cpu().numpy(),
            "zs_tags": ztag,
        })

    H, W = test_ds.out_hw
    render_demo_grid(
        samples,
        str(out_png),
        title=f"v1.3 Decoupled ({H}x{W}, {tag}) · Seg+Depth FPN + Indep Normal · 1 Forward -> 4 Capabilities",
    )
    return zs_tags


def _print_table_288(
    metrics_map: Dict[str, Dict],
    deltas: Dict[str, Dict],
    zs_map: Dict[str, Dict[str, float]],
) -> None:
    print("\n=== Canonical 288x384 Main Table (Single-Scale, No TTA, last.pt) ===", flush=True)
    header = (
        f"{'Arm':24s} | {'Seg mIoU↑':>9s} | {'AbsRel↓':>8s} | {'δ1↑':>7s} | "
        f"{'Norm°↓':>7s} | {'<11.25°↑':>8s} | {'Δm vs ST':>9s} | {'ZS C10/Pet':>13s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for arm, m in metrics_map.items():
        dm = deltas.get(arm, {}).get("delta_m_pct", 0.0)
        zs = zs_map.get(arm, {})
        zs_str = (
            f"{zs['zs_cifar10_top1']:.1f}/{zs['zs_pets37_top1']:.1f}"
            if "zs_cifar10_top1" in zs
            else "N/A"
        )
        print(
            f"{arm:24s} | {m['seg_miou']:8.2f}% | {m['depth_absrel']:8.4f} | "
            f"{m['depth_delta1']:7.4f} | {m['norm_mean_deg']:6.2f}° | "
            f"{m['norm_11_25']:7.2f}% | {dm:+8.2f}% | {zs_str:>13s}",
            flush=True,
        )


def _print_table_384(
    arm: str,
    m: Dict,
    zs: Dict[str, float],
    flops: Dict[str, float],
) -> None:
    print("\n=== Separate High-Resolution 384x512 Table (Do NOT mix into 288x384!) ===", flush=True)
    zs_str = (
        f"C10={zs['zs_cifar10_top1']:.2f}% / Pet37={zs['zs_pets37_top1']:.2f}%"
        if "zs_cifar10_top1" in zs
        else "N/A"
    )
    print(
        f"  [{arm}] Params={flops['params_M']}M | GFLOPs={flops['gflops']}G | "
        f"Seg={m['seg_miou']:.2f}% (PixAcc {m['seg_pix_acc']:.2f}%) | "
        f"Depth AbsRel={m['depth_absrel']:.4f} δ1={m['depth_delta1']:.4f} RMSE={m['depth_rmse']:.4f} | "
        f"Norm={m['norm_mean_deg']:.2f}° (<11.25° {m['norm_11_25']:.2f}%) | ZS: {zs_str}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 v1.3 Decoupled High-Res Decoder & Loss Suite")
    parser.add_argument("--stage1-ckpt", type=str, required=True, help="Path to v1 E3 or v1.2 Stage-1 checkpoint")
    parser.add_argument("--phis-stats", type=str, required=True, help="Path to phis_stats.pt or phis_stats_5t.pt")
    parser.add_argument("--out-dir", type=str, default="/content/outputs_v13")
    parser.add_argument("--tag", type=str, default="preval_v1", help="Run tag, e.g., preval_v1 or final_v12")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true", default=False)
    parser.add_argument("--edge-refine", action="store_true", default=False, dest="use_edge_refine")
    parser.add_argument("--no-edge-refine", action="store_false", dest="use_edge_refine")
    parser.add_argument("--skip-zs", action="store_true", default=False)
    parser.add_argument("--skip-latency", action="store_true", default=False)
    args = parser.parse_args()

    t_all = time.time()
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    use_compile = not args.no_compile
    use_edge_refine = bool(args.use_edge_refine)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    print(
        f"=== Phase 2 v1.3 Start | tag={args.tag} | GPU={torch.cuda.get_device_name(0)} | "
        f"PyTorch={torch.__version__} | compile={use_compile} | edge_refine={use_edge_refine} ===",
        flush=True,
    )

    # 1. Profile exact Params & GFLOPs @ 288x384 and 384x512
    print("\n=== [1/5] Profiling Params & GFLOPs (FlopCounterMode) ===", flush=True)
    probe_v1 = IndependentHeadsMTLModel(pretrained=False).to(device)
    flops_v1_288 = profile_model_flops(probe_v1, (1, 3, 288, 384))
    del probe_v1

    probe_v13 = DecoupledHighResMTLModel(
        pretrained=False,
        use_edge_refine=use_edge_refine,
        decoupled_normal=True,
    ).to(device)
    flops_v13_288 = profile_model_flops(probe_v13, (1, 3, 288, 384))
    flops_v13_384 = profile_model_flops(probe_v13, (1, 3, 384, 512))
    del probe_v13
    torch.cuda.empty_cache()

    flops_summary = {
        "v1_3x_independent_heads_288x384": flops_v1_288,
        "v13_decoupled_highres_288x384": flops_v13_288,
        "v13_decoupled_highres_384x512": flops_v13_384,
        "params_saved_vs_v1_pct": round((1.0 - flops_v13_288["params_M"] / flops_v1_288["params_M"]) * 100.0, 2),
        "gflops_delta_vs_v1_288_pct": round((flops_v13_288["gflops"] / flops_v1_288["gflops"] - 1.0) * 100.0, 2),
    }
    print(json.dumps(flops_summary, indent=2), flush=True)

    # 2. Setup Zero-Shot Evaluator & measure frozen Stage-1 reference
    zs_eval: Optional[DualZeroShotEvaluator] = None
    zs_results: Dict[str, Dict[str, float]] = {}
    if not args.skip_zs:
        print("\n=== [2/5] Initializing DualZeroShotEvaluator & Stage-1 Frozen Baseline ===", flush=True)
        try:
            zs_eval = DualZeroShotEvaluator(args.phis_stats, args.stage1_ckpt, device=device)
            ck = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
            bb_s1 = RADIOViTSmall(pretrained=False, drop_path_rate=0.0).to(device).eval()
            bb_s1.load_state_dict(ck["backbone_state_dict"], strict=True)
            zs_results["stage1_frozen"] = zs_eval.eval_backbone(bb_s1)
            print(f"  [stage1_frozen] Zero-Shot: {zs_results['stage1_frozen']}", flush=True)
            del bb_s1
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[Warn] DualZeroShotEvaluator disabled due to: {e}", flush=True)
            zs_eval = None
    else:
        print("\n=== [2/5] Skipping DualZeroShotEvaluator (--skip-zs) ===", flush=True)

    # 3. Load tanganke/nyuv2 dataset once
    print("\n=== [3/5] Running Canonical 288x384 Ablations (v13_arch -> v13_arch_loss) ===", flush=True)
    from datasets import load_dataset

    nyu = load_dataset("tanganke/nyuv2")
    test_key = "val" if "val" in nyu else "test"

    train_ds_288 = NYUv2MTLDataset(nyu["train"], is_train=True, out_hw=(288, 384))
    test_ds_288 = NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=(288, 384))
    train_bank_288 = GPUNYUv2Bank(train_ds_288.samples, device=device)
    test_bank_288 = GPUNYUv2Bank(test_ds_288.samples, device=device)
    print(f"[NYUv2 288x384] GPU bank ready: train={train_bank_288.n}, test={test_bank_288.n}", flush=True)

    canonical_288: Dict[str, Dict] = {}

    # Arm 1: v13_arch_288x384 (pure architecture upgrade, standard v1 losses)
    r_arch = train_v13_mtl(
        arm_name="v13_arch_288x384",
        stage1_ckpt=args.stage1_ckpt,
        train_bank=train_bank_288,
        test_bank=test_bank_288,
        use_edge_refine=use_edge_refine,
        decoupled_normal=True,
        use_dice=False,
        use_geo_consist=False,
        use_compile=use_compile,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        seed=args.seed,
        device=device,
        out_dir=out_root / "v13_arch_288x384",
    )
    canonical_288["v13_arch_288x384"] = r_arch["metrics"]
    if zs_eval is not None:
        zs_results["v13_arch_288x384"] = zs_eval.eval_backbone(r_arch["model"].backbone)
        print(f"  [v13_arch_288x384] Zero-Shot: {zs_results['v13_arch_288x384']}", flush=True)
    del r_arch
    gc.collect()
    torch.cuda.empty_cache()

    # Arm 2: v13_arch_loss_288x384 (+ CE+Dice + 48-perm-calibrated depth-normal consistency)
    nyu_perm_288, nyu_signs_288, cal_cos_288, cal_top5_288 = calibrate_nyu_normal_signs(
        train_bank_288, return_stats=True
    )
    use_geo_288 = cal_cos_288 >= 0.60
    if not use_geo_288:
        print(
            f"[GeoCalib][Warn] 288x384 best GT cos={cal_cos_288:.4f} < 0.60; "
            "disabling depth_normal_consistency_loss (keeping seg_ce_dice_loss).",
            flush=True,
        )
    r_arch_loss = train_v13_mtl(
        arm_name="v13_arch_loss_288x384",
        stage1_ckpt=args.stage1_ckpt,
        train_bank=train_bank_288,
        test_bank=test_bank_288,
        use_edge_refine=use_edge_refine,
        decoupled_normal=True,
        use_dice=True,
        use_geo_consist=use_geo_288,
        use_compile=use_compile,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        seed=args.seed,
        device=device,
        out_dir=out_root / "v13_arch_loss_288x384",
        nyu_perm=nyu_perm_288,
        nyu_signs=nyu_signs_288,
    )
    canonical_288["v13_arch_loss_288x384"] = r_arch_loss["metrics"]
    if zs_eval is not None:
        zs_results["v13_arch_loss_288x384"] = zs_eval.eval_backbone(r_arch_loss["model"].backbone)
        print(f"  [v13_arch_loss_288x384] Zero-Shot: {zs_results['v13_arch_loss_288x384']}", flush=True)

    latency_288: Dict = {}
    if not args.skip_latency:
        print("  [Latency 288x384] Benchmarking Eager FP32/FP16 & torch.compile(reduce-overhead) FP16...", flush=True)
        latency_288 = benchmark_v13_latency(
            r_arch_loss["model"], hw=(288, 384), device=device, allow_compile=use_compile
        )
        print(f"  [Latency 288x384] {json.dumps(latency_288)}", flush=True)

    # Free 288x384 GPU banks before allocating 384x512 banks
    del r_arch_loss, train_bank_288, test_bank_288, train_ds_288, test_ds_288
    _reset_compiler_caches()
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Separate High-Resolution 384x512 Arm + Demo PNG
    print("\n=== [4/5] Running High-Res 384x512 Arm & Rendering 4-Capability Demo PNG ===", flush=True)
    train_ds_384 = NYUv2MTLDataset(nyu["train"], is_train=True, out_hw=(384, 512))
    test_ds_384 = NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=(384, 512))
    train_bank_384 = GPUNYUv2Bank(train_ds_384.samples, device=device)
    test_bank_384 = GPUNYUv2Bank(test_ds_384.samples, device=device)
    print(f"[NYUv2 384x512] GPU bank ready: train={train_bank_384.n}, test={test_bank_384.n}", flush=True)

    nyu_perm_384, nyu_signs_384, cal_cos_384, cal_top5_384 = calibrate_nyu_normal_signs(
        train_bank_384, return_stats=True
    )
    use_geo_384 = cal_cos_384 >= 0.60
    if not use_geo_384:
        print(
            f"[GeoCalib][Warn] 384x512 best GT cos={cal_cos_384:.4f} < 0.60; "
            "disabling depth_normal_consistency_loss (keeping seg_ce_dice_loss).",
            flush=True,
        )
    r_384 = train_v13_mtl(
        arm_name="v13_full_384x512",
        stage1_ckpt=args.stage1_ckpt,
        train_bank=train_bank_384,
        test_bank=test_bank_384,
        use_edge_refine=use_edge_refine,
        decoupled_normal=True,
        use_dice=True,
        use_geo_consist=use_geo_384,
        use_compile=use_compile,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        seed=args.seed,
        device=device,
        out_dir=out_root / "v13_full_384x512",
        nyu_perm=nyu_perm_384,
        nyu_signs=nyu_signs_384,
    )
    metrics_384 = r_384["metrics"]
    if zs_eval is not None:
        zs_results["v13_full_384x512"] = zs_eval.eval_backbone(r_384["model"].backbone)
        print(f"  [v13_full_384x512] Zero-Shot: {zs_results['v13_full_384x512']}", flush=True)

    demo_path = out_root / f"demo_v13_384x512_{args.tag}.png"
    demo_zs_tags = render_v13_demo(
        model=r_384["model"],
        test_ds=test_ds_384,
        zs_eval=zs_eval,
        out_png=demo_path,
        tag=args.tag,
        device=device,
    )

    latency_384: Dict = {}
    if not args.skip_latency:
        print("  [Latency 384x512] Benchmarking Eager FP32/FP16 & torch.compile(reduce-overhead) FP16...", flush=True)
        latency_384 = benchmark_v13_latency(
            r_384["model"], hw=(384, 512), device=device, allow_compile=use_compile
        )
        print(f"  [Latency 384x512] {json.dumps(latency_384)}", flush=True)

    del r_384, train_bank_384, test_bank_384
    _reset_compiler_caches()
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Compute Maninis Delta-m vs E0_st_full_ft (60.39 / 0.1425 / 20.00) & save separated tables
    delta_keys = ("seg_miou", "depth_absrel", "norm_mean_deg")
    delta_288_vs_st = {
        k: compute_delta_m(v, V1_E0_ST_FULL_FT, delta_keys) for k, v in canonical_288.items()
    }
    delta_288_vs_v1_e4 = {
        k: compute_delta_m(v, V1_E4_JOINT_BAL, delta_keys) for k, v in canonical_288.items()
    }
    delta_384_vs_288_st_ref = compute_delta_m(metrics_384, V1_E0_ST_FULL_FT, delta_keys)

    _print_table_288(canonical_288, delta_288_vs_st, zs_results)
    _print_table_384(
        "v13_full_384x512",
        metrics_384,
        zs_results.get("v13_full_384x512", {}),
        flops_v13_384,
    )

    print("\n=== [5/5] Saving v1.3 Master Summary JSON ===", flush=True)
    summary = {
        "tag": args.tag,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "total_sec": round(time.time() - t_all, 1),
        "args": vars(args),
        "reference_288x384_baselines": {
            "E0_st_full_ft": V1_E0_ST_FULL_FT,
            "v1_E4_joint_bal": V1_E4_JOINT_BAL,
        },
        "flops_comparison": flops_summary,
        "geo_calibration": {
            "288x384": {
                "perm": list(nyu_perm_288),
                "signs": list(nyu_signs_288),
                "gt_cos": round(cal_cos_288, 4),
                "geo_consist_enabled": bool(use_geo_288),
                "top5_scores": cal_top5_288,
            },
            "384x512": {
                "perm": list(nyu_perm_384),
                "signs": list(nyu_signs_384),
                "gt_cos": round(cal_cos_384, 4),
                "geo_consist_enabled": bool(use_geo_384),
                "top5_scores": cal_top5_384,
            },
        },
        "canonical_288x384_table": {
            "protocol": "288x384 single-scale, no TTA, last.pt",
            "test_metrics": canonical_288,
            "delta_m_vs_E0_st_full_ft": delta_288_vs_st,
            "delta_m_vs_v1_E4_joint_bal": delta_288_vs_v1_e4,
            "zero_shot_metrics": {
                k: v for k, v in zs_results.items() if k in ("stage1_frozen", "v13_arch_288x384", "v13_arch_loss_288x384")
            },
            "latency_288x384": latency_288,
        },
        "high_res_384x512_table": {
            "protocol": "384x512 high-resolution single-scale, no TTA, last.pt (SEPARATE TABLE; never mix with 288x384)",
            "test_metrics": {"v13_full_384x512": metrics_384},
            "delta_m_vs_288_E0_st_ref_cross_res_note": delta_384_vs_288_st_ref,
            "zero_shot_metrics": (
                {"v13_full_384x512": zs_results["v13_full_384x512"]} if "v13_full_384x512" in zs_results else {}
            ),
            "flops_384x512": flops_v13_384,
            "latency_384x512": latency_384,
        },
        "demo_png": str(demo_path),
        "demo_zs_tags": demo_zs_tags,
    }
    summary_path = out_root / f"v13_summary_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
