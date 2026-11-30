"""
v1.4b Zero-Drift Joint Fine-Tuning Benchmark Runner (CLI).

Runs and compares against the frozen Stage-1 zero-shot baseline & E0_st_full_ft:
  1. Frozen Stage-1 Baseline Zero-Shot (CIFAR-10 1k + Oxford-IIIT Pets-37 1k)
  2. v14_zs_4pool     : 4th equal-norm gradient pool {seg, depth, normal, siglip_replay}
                        with 2,000 shuffled general images (ADE20K + COCO)
  3. v14_zs_full_lora : Full-Block rank=16 LoRA (qkv, proj, fc1, fc2 across blocks 0..11)
                        with static weight merge (<1e-4 diff, 0 extra overhead) & 0.00 pt
                        base-weight zero-shot verification

Computes Maninis Delta-m vs E0_st_full_ft (60.39 / 0.1425 / 20.00), FP16 latency,
and zero-shot retention, saving v14_zs_summary_<tag>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

# Ensure v1_code/ modules resolve cleanly regardless of caller CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import torch

from eval_utils import compute_delta_m
from hybrid_student import benchmark_fp16_latency
from phase0_fast_mtl import GPUNYUv2Bank
from stage2_v14_zs import (
    DualZeroShotEvaluator,
    load_stage1_vit_backbone,
    prepare_general_replay_bank_v14,
    train_v14_zs_4pool,
    train_v14_zs_full_lora,
)
from train_stage2 import NYUv2MTLDataset, seed_everything


# Exact Phase 0 / v1 E0_st_full_ft reference on NYUv2-MTL (288x384 single-scale, NO TTA)
E0_ST_FULL_FT_REF: Dict[str, float] = {
    "seg_miou": 60.39,
    "depth_absrel": 0.1425,
    "norm_mean_deg": 20.00,
}


def compute_zs_retention(
    zs_metrics: Dict[str, float],
    zs_baseline: Dict[str, float],
) -> Dict[str, float]:
    """Compute exact point drift and percentage retention relative to frozen Stage-1 baseline."""
    c10_base = zs_baseline["zs_cifar10_top1"]
    pet_base = zs_baseline["zs_pets37_top1"]
    c10 = zs_metrics["zs_cifar10_top1"]
    pet = zs_metrics["zs_pets37_top1"]
    return {
        "delta_cifar10_pt": round(c10 - c10_base, 2),
        "delta_pets37_pt": round(pet - pet_base, 2),
        "cifar10_retention_pct": round(100.0 * c10 / max(1e-6, c10_base), 2),
        "pets37_retention_pct": round(100.0 * pet / max(1e-6, pet_base), 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run v1.4b zero-drift joint fine-tuning arms (4-pool replay & Full-Block LoRA)."
    )
    parser.add_argument("--stage1-ckpt", type=str, required=True, help="Path to Stage-1 checkpoint (v1 E3 or v1.2).")
    parser.add_argument("--phis-stats", type=str, required=True, help="Path to PHI-S stats .pt file.")
    parser.add_argument("--out-dir", type=str, default="/content/outputs_v14_zs", help="Output directory.")
    parser.add_argument("--tag", type=str, default="v14b", help="Run tag for summary JSON filename.")
    parser.add_argument("--epochs", type=int, default=60, help="Stage-2 training epochs (default: 60).")
    parser.add_argument("--batch-size", type=int, default=16, help="Stage-2 batch size (default: 16).")
    parser.add_argument("--alpha-zs", type=float, default=0.35, help="4th pool replay grad fraction (default: 0.35).")
    parser.add_argument("--lora-rank", type=int, default=16, help="Full-Block LoRA rank (default: 16).")
    parser.add_argument("--lr-head", type=float, default=1e-3, help="Decoder head learning rate (default: 1e-3).")
    parser.add_argument("--lr-backbone", type=float, default=5e-5, help="Backbone LR for 4-pool arm (default: 5e-5).")
    parser.add_argument("--lr-lora", type=float, default=3e-4, help="Full-Block LoRA LR (default: 3e-4).")
    parser.add_argument("--n-replay", type=int, default=2000, help="General unlabeled replay pool size (default: 2000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile during training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_all = time.time()
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_compile = not args.no_compile

    print(
        f"=== v1.4b Zero-Drift ZS Suite | tag={args.tag} | ckpt={args.stage1_ckpt} | "
        f"alpha_zs={args.alpha_zs} | lora_rank={args.lora_rank} | compile={use_compile} ===",
        flush=True,
    )

    # 1. Load tanganke/nyuv2 (288x384) into GPU-resident tensor bank
    print("\n=== [1/5] Loading tanganke/nyuv2 (288x384) -> GPU Bank ===", flush=True)
    from datasets import load_dataset

    nyu = load_dataset("tanganke/nyuv2")
    test_key = "val" if "val" in nyu else "test"
    train_ds = NYUv2MTLDataset(nyu["train"], is_train=True, out_hw=(288, 384))
    test_ds = NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=(288, 384))
    train_bank = GPUNYUv2Bank(train_ds.samples, device=device)
    test_bank = GPUNYUv2Bank(test_ds.samples, device=device)
    print(f"[NYUv2] Ready: train={train_bank.n}, test={test_bank.n}, hw={train_bank.hw}", flush=True)

    # 2. Frozen Stage-1 Baseline Zero-Shot Evaluation
    print("\n=== [2/5] Evaluating Frozen Stage-1 Zero-Shot Baseline ===", flush=True)
    zs_eval = DualZeroShotEvaluator(args.phis_stats, args.stage1_ckpt, device=device)
    bb_frozen = load_stage1_vit_backbone(args.stage1_ckpt, device=device, drop_path_rate=0.0).eval()
    zs_frozen = zs_eval.eval_backbone(bb_frozen)
    print(f"  [Frozen Stage-1 Baseline] Zero-Shot: {zs_frozen}", flush=True)
    del bb_frozen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Prepare 2,000-image general unlabeled replay bank
    print("\n=== [3/5] Caching General Unlabeled Replay Pool (ADE20K + COCO) ===", flush=True)
    replay_imgs_cpu, replay_embs_gpu = prepare_general_replay_bank_v14(
        stage1_ckpt=args.stage1_ckpt,
        phis_stats_path=args.phis_stats,
        n_images=args.n_replay,
        img_size=384,
        seed=20261125,
        device=device,
    )

    # 4. Arm 1: v14_zs_4pool (4th Equal-Norm Gradient Pool)
    print(f"\n=== [4/5] Running v14_zs_4pool (alpha_zs={args.alpha_zs}, epochs={args.epochs}) ===", flush=True)
    res_4pool = train_v14_zs_4pool(
        stage1_ckpt=args.stage1_ckpt,
        phis_stats_path=args.phis_stats,
        train_bank=train_bank,
        test_bank=test_bank,
        replay_imgs_cpu=replay_imgs_cpu,
        replay_embs_gpu=replay_embs_gpu,
        alpha_zs=args.alpha_zs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        use_compile=use_compile,
        seed=args.seed,
        device=device,
        out_dir=out_dir,
    )
    zs_4pool = zs_eval.eval_backbone(res_4pool["model"].backbone)
    print(f"  [v14_zs_4pool] Zero-Shot: {zs_4pool}", flush=True)
    lat_4pool = benchmark_fp16_latency(res_4pool["model"], hw=(288, 384), device=device)
    del res_4pool["model"], replay_imgs_cpu, replay_embs_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Arm 2: v14_zs_full_lora (Full-Block rank=16 MTL LoRA Residual Decoupling)
    print(f"\n=== [5/5] Running v14_zs_full_lora (rank={args.lora_rank}, epochs={args.epochs}) ===", flush=True)
    res_lora = train_v14_zs_full_lora(
        stage1_ckpt=args.stage1_ckpt,
        train_bank=train_bank,
        test_bank=test_bank,
        lora_rank=args.lora_rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_lora=args.lr_lora,
        use_compile=use_compile,
        seed=args.seed,
        device=device,
        out_dir=out_dir,
    )
    zs_lora_base = zs_eval.eval_backbone(res_lora["base_backbone"])
    zs_lora_merged = zs_eval.eval_backbone(res_lora["merged_model"].backbone)
    print(f"  [v14_zs_full_lora (Base Path -> 0-drift)] Zero-Shot: {zs_lora_base}", flush=True)
    print(f"  [v14_zs_full_lora (Merged MTL Path)]     Zero-Shot: {zs_lora_merged}", flush=True)
    del res_lora["model"], res_lora["merged_model"], res_lora["base_backbone"]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Compute Delta-m vs E0_st_full_ft (60.39 / 0.1425 / 20.00) & ZS retention
    stage2_metrics = {
        "v14_zs_4pool": res_4pool["metrics"],
        "v14_zs_full_lora_unmerged": res_lora["metrics"],
        "v14_zs_full_lora_merged": res_lora["merged_metrics"],
    }
    delta_m_vs_st = {
        arm: compute_delta_m(m, E0_ST_FULL_FT_REF, ("seg_miou", "depth_absrel", "norm_mean_deg"))
        for arm, m in stage2_metrics.items()
    }

    zs_results = {
        "frozen_stage1_baseline": zs_frozen,
        "v14_zs_4pool": zs_4pool,
        "v14_zs_full_lora_base": zs_lora_base,
        "v14_zs_full_lora_merged": zs_lora_merged,
    }
    zs_retention = {
        arm: compute_zs_retention(zm, zs_frozen)
        for arm, zm in zs_results.items()
    }

    summary = {
        "tag": args.tag,
        "stage1_ckpt": args.stage1_ckpt,
        "phis_stats": args.phis_stats,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "total_sec": round(time.time() - t_all, 1),
        "args": vars(args),
        "e0_st_full_ft_ref": E0_ST_FULL_FT_REF,
        "stage2_test_metrics": stage2_metrics,
        "delta_m_vs_E0_st_full_ft": delta_m_vs_st,
        "zero_shot_metrics": zs_results,
        "zero_shot_retention": zs_retention,
        "latency_and_flops": {
            "v14_zs_4pool": lat_4pool,
            "v14_zs_full_lora": res_lora["merge_verification"],
        },
    }

    summary_path = out_dir / f"v14_zs_summary_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Saved summary to {summary_path} ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
