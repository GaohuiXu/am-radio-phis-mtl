"""
Phase 2 End-to-End Stage 1 -> Stage 2 Master Runner.

Supports the three Phase 2 execution session groups:
  - `s1`        : `v1_1_3t_24` + `v1_2a_3t_hr_mid` (60k scale + DA-V2 48x48 + dino_mid)
  - `s2`        : `v1_2b_4t_sam,v1_2c_4t_dsine,v1_2d_5t_all` (4T/5T sharing rolling windows!)
  - `s5_hybrid` : `v1_4a_hybrid_5t` using `hybrid_student.RADIOHybridStudent` + `NativePyramidMTLModel`

Immediately after Stage 1 completes for each arm, runs:
  1. NYUv2-MTL Stage 2 (`E3_frozen` 60 ep + `P0_B0` `E4_joint_bal` 60 ep on `288x384`, 3 independent
     `LiteDPTHead`s for ViT-Small arms; `NativePyramidMTLModel` + FP16 latency benchmark for `s5_hybrid`).
  2. `DualZeroShotEvaluator` (CIFAR-10 1k + Pets-37 1k) on BOTH Stage-1 frozen & Stage-2 `E4_joint_bal`.
  3. `compute_delta_m` vs `E0_st_full_ft` (`seg_miou=60.39, depth_absrel=0.1425, norm_mean_deg=20.00`).
  4. Saves master summary JSON under `--out-dir` (and mirrors to Drive if mounted).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from eval_utils import compute_delta_m
from phase0_fast_mtl import GPUNYUv2Bank, train_phase0_joint_mtl
from run_phase0 import DualZeroShotEvaluator
from stage2_mtl import LiteDPTHead, NYUv2MetricTracker, depth_loss, normal_loss, seg_loss
from student_radio import RADIOViTSmall
from student_radio_v2 import TEACHER_PRESETS, _strip_compile_prefix
from train_stage1_v2 import (
    _atomic_copy_file,
    _atomic_write_text,
    resolve_optional_mirror_dir,
    resolve_phis_stats_path,
    run_stage1_training,
)
from train_stage2 import NYUv2MTLDataset, seed_everything


SESSION_GROUPS: Dict[str, List[str]] = {
    "s1": ["v1_1_3t_24", "v1_2a_3t_hr_mid"],
    "s2": ["v1_2b_4t_sam", "v1_2c_4t_dsine", "v1_2d_5t_all"],
    "s2a": ["v1_2b_4t_sam", "v1_2c_4t_dsine"],
    "s2b": ["v1_2d_5t_all"],
    "s5_hybrid": ["v1_4a_hybrid_5t"],
    "s5_hybrid_3t": ["v1_4a_hybrid_3t"],
}

E0_ST_FULL_FT_REF: Dict[str, float] = {
    "seg_miou": 60.39,
    "depth_absrel": 0.1425,
    "norm_mean_deg": 20.00,
}

E0_INIT_FROZEN_REF: Dict[str, float] = {
    "seg_miou": 50.18,
    "depth_absrel": 0.1739,
    "norm_mean_deg": 23.84,
}


class _ViTPyramidWrapper(nn.Module):
    def __init__(self, backbone: RADIOViTSmall):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p0, p1, p2, p3 = self.backbone.forward_backbone(x, return_pyramid=True)["pyramid"]
        return p0, p1, p2, p3


def _make_stage2_lr_lambda(warmup_steps: int, total_steps: int) -> Callable[[int], float]:
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return _fn


def _create_adamw(param_groups: List[Dict[str, Any]]) -> torch.optim.AdamW:
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(param_groups, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(param_groups)


def _load_nyuv2_banks(device: str) -> Tuple[GPUNYUv2Bank, GPUNYUv2Bank]:
    from datasets import load_dataset

    print("[NYUv2] Loading tanganke/nyuv2 (288x384) -> GPU-resident bank...", flush=True)
    nyu = load_dataset("tanganke/nyuv2")
    test_key = "val" if "val" in nyu else "test"
    train_ds = NYUv2MTLDataset(nyu["train"], is_train=True, out_hw=(288, 384))
    test_ds = NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=(288, 384))
    train_bank = GPUNYUv2Bank(train_ds.samples, device=device)
    test_bank = GPUNYUv2Bank(test_ds.samples, device=device)
    print(f"[NYUv2] GPU bank ready: train={train_bank.n}, test={test_bank.n}", flush=True)
    return train_bank, test_bank


def train_vit_e3_frozen_fast(
    arm_name: str,
    stage1_ckpt: str,
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    use_compile: bool = True,
    seed: int = 42,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Fast GPU-resident `E3_frozen` evaluator (3 independent `LiteDPTHead`s on frozen Stage-1 ViT-Small, 288x384).
    Strictly matches `train_stage2.py` `mode="frozen"` protocol with zero cross-task gradient conflict.
    """
    t0 = time.time()
    ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    backbone = RADIOViTSmall(pretrained=False, drop_path_rate=0.05).to(device)
    backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()

    bb_wrapper = _ViTPyramidWrapper(backbone)
    bb_fn: nn.Module = torch.compile(bb_wrapper, mode="default") if use_compile else bb_wrapper

    cc_major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    steps_per_ep = max(1, train_bank.n // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, 3 * steps_per_ep)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    task_specs = (
        ("seg", 13, seg_loss),
        ("depth", 1, depth_loss),
        ("normal", 3, normal_loss),
    )

    all_metrics: Dict[str, Any] = {}
    for task, out_ch, loss_fn in task_specs:
        seed_everything(seed)
        head = LiteDPTHead(in_dim=384, mid_dim=128, out_channels=out_ch).to(device)
        head.to(memory_format=torch.channels_last)
        opt = _create_adamw([{"params": head.parameters(), "lr": lr_head, "weight_decay": 1e-4}])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_stage2_lr_lambda(warmup_steps, total_steps))
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

        t_task = time.time()
        for ep in range(1, epochs + 1):
            head.train()
            perm = torch.randperm(train_bank.n, device=device)
            ep_loss = 0.0
            for s in range(steps_per_ep):
                idx = perm[s * batch_size : (s + 1) * batch_size]
                batch = train_bank.sample_batch(idx, augment=True)
                imgs = batch["image"]
                tgt = batch[task]
                out_hw = imgs.shape[-2:]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    with torch.no_grad():
                        p0, p1, p2, p3 = bb_fn(imgs)
                    pred = head([p0, p1, p2, p3], out_hw)
                    loss = loss_fn(pred, tgt)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                    opt.step()
                sched.step()
                ep_loss += float(loss.detach().item())

            if ep in (1, epochs // 2, epochs):
                print(
                    f"  [{arm_name} | E3_frozen | {task:6s}] ep {ep:02d}/{epochs} "
                    f"loss={ep_loss / steps_per_ep:.4f} ({time.time() - t_task:.1f}s)",
                    flush=True,
                )

        # Strict last.pt test evaluation
        head.eval()
        tracker = NYUv2MetricTracker(num_classes=13)
        with torch.no_grad():
            for start in range(0, test_bank.n, batch_size):
                idx = torch.arange(start, min(start + batch_size, test_bank.n), device=device)
                b = test_bank.sample_batch(idx, augment=False)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    p0, p1, p2, p3 = bb_fn(b["image"])
                    pred = head([p0, p1, p2, p3], b["image"].shape[-2:])
                if task == "seg":
                    tracker.update_seg(pred, b["seg"])
                elif task == "depth":
                    tracker.update_depth(pred, b["depth"])
                else:
                    tracker.update_normal(pred, b["normal"])

        t_metrics = tracker.compute()
        all_metrics.update(t_metrics)
        print(f"  >>> [{arm_name} | E3_frozen | {task:6s}] TEST: {t_metrics}", flush=True)
        if out_dir is not None:
            torch.save(
                {
                    "task": task,
                    "mode": "frozen",
                    "head_state_dict": _strip_compile_prefix(head.state_dict()),
                    "metrics": t_metrics,
                },
                out_dir / f"{task}_last.pt",
            )
        del head, opt, sched
        torch.cuda.empty_cache()

    all_metrics["elapsed_sec"] = round(time.time() - t0, 1)
    if out_dir is not None:
        _atomic_write_text(out_dir / "metrics.json", json.dumps(all_metrics, indent=2))
    del backbone, bb_wrapper, bb_fn
    torch.cuda.empty_cache()
    return all_metrics


def _eval_stage2_zs(
    zs_eval: Optional[DualZeroShotEvaluator],
    phis_path: Path,
    stage1_ckpt: str,
    backbone: nn.Module,
    device: str,
) -> Tuple[DualZeroShotEvaluator, Dict[str, float]]:
    if zs_eval is None:
        zs_eval = DualZeroShotEvaluator(str(phis_path), stage1_ckpt, device=device)
    ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    zs_eval.anchor.adaptor.load_state_dict(ck["siglip_sum_adaptor"], strict=True)
    zs_eval.anchor.adaptor.eval()
    raw_bb = getattr(backbone, "_orig_mod", backbone)
    return zs_eval, zs_eval.eval_backbone(raw_bb, batch_size=32)


def run_hybrid_stage2(
    arm_name: str,
    stage1_ckpt: str,
    phis_path: Path,
    hybrid_arch: str,
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    zs_eval: Optional[DualZeroShotEvaluator],
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_backbone: float = 5e-5,
    use_compile: bool = True,
    seed: int = 42,
    device: str = "cuda",
    arm_out_dir: Optional[Path] = None,
    eval_zs: bool = True,
) -> Tuple[Dict[str, Any], Optional[DualZeroShotEvaluator]]:
    """Run Stage 2 (`E3_frozen` + `E4_joint_bal`) + FP16 latency benchmark for `v1_4a_hybrid_5t`."""
    from hybrid_student import NativePyramidMTLModel, RADIOHybridStudent, benchmark_fp16_latency

    class _HybridPyrWrapper(nn.Module):
        def __init__(self, m: NativePyramidMTLModel):
            super().__init__()
            self.m = m

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            raw = self.m.forward_pyramid(x)
            return tuple(raw["pyramid"]) if isinstance(raw, dict) else tuple(raw)

    ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    cc_major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    use_amp_joint = amp_dtype == torch.bfloat16
    steps_per_ep = max(1, train_bank.n // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, 3 * steps_per_ep)

    # 1. Stage-1 frozen zero-shot eval
    if eval_zs:
        zs_bb = RADIOHybridStudent(arch=hybrid_arch, pretrained=False, drop_path_rate=0.0).to(device).eval()
        zs_bb.load_state_dict(ck["backbone_state_dict"], strict=True)
        zs_eval, zs_s1 = _eval_stage2_zs(zs_eval, phis_path, stage1_ckpt, zs_bb, device)
        print(f"  [{arm_name} | Stage-1 Frozen] Zero-Shot: {zs_s1}", flush=True)
        del zs_bb
        torch.cuda.empty_cache()
    else:
        zs_s1 = {}

    def _run_native_mtl(mode_tag: str, joint: bool) -> Tuple[Dict[str, Any], NativePyramidMTLModel]:
        seed_everything(seed)
        t_run = time.time()
        model = NativePyramidMTLModel(arch=hybrid_arch, pretrained=False, drop_path_rate=0.05).to(device)
        model.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)

        bb_params = list(model.backbone.parameters())
        dec_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]

        if not joint:
            for p in bb_params:
                p.requires_grad_(False)
            model.backbone.eval()
            opt = _create_adamw([{"params": dec_params, "lr": lr_head, "weight_decay": 1e-4}])
        else:
            opt = _create_adamw([
                {"params": dec_params, "lr": lr_head, "weight_decay": 1e-4},
                {"params": bb_params, "lr": lr_backbone, "weight_decay": 0.05},
            ])

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_stage2_lr_lambda(warmup_steps, total_steps))
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        pyr_wrap = _HybridPyrWrapper(model)
        bb_fn: nn.Module = torch.compile(pyr_wrap, mode="default") if use_compile else pyr_wrap

        for ep in range(1, epochs + 1):
            freeze_bb = (not joint) or (ep <= 5)
            model.train()
            if freeze_bb:
                model.backbone.eval()
            perm = torch.randperm(train_bank.n, device=device)
            ep_l = {"seg": 0.0, "depth": 0.0, "normal": 0.0}

            for s in range(steps_per_ep):
                idx = perm[s * batch_size : (s + 1) * batch_size]
                batch = train_bank.sample_batch(idx, augment=True)
                imgs = batch["image"]
                t_seg, t_dep, t_nrm = batch["seg"], batch["depth"], batch["normal"]
                out_hw = imgs.shape[-2:]
                opt.zero_grad(set_to_none=True)

                if freeze_bb:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        with torch.no_grad():
                            pyr = list(bb_fn(imgs))
                        p_seg, p_dep, p_nrm = model.decode_from_pyramid(pyr, imgs, out_hw)
                        l_seg = seg_loss(p_seg, t_seg)
                        l_dep = depth_loss(p_dep, t_dep)
                        l_nrm = normal_loss(p_nrm, t_nrm)
                        tot_l = l_seg + l_dep + l_nrm
                    if scaler.is_enabled():
                        scaler.scale(tot_l).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        tot_l.backward()
                        torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                        opt.step()
                else:
                    # 1-backward Shared-Pyramid GradNorm across {seg, depth, normal}
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                        pyr = list(bb_fn(imgs))
                    pyr_d = [p.detach().requires_grad_(True) for p in pyr]
                    fused_gs = [torch.zeros_like(p, dtype=torch.float32) for p in pyr]
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                        p_seg, p_dep, p_nrm = model.decode_from_pyramid(pyr_d, imgs, out_hw)
                        l_seg = seg_loss(p_seg, t_seg)
                        l_dep = depth_loss(p_dep, t_dep)
                        l_nrm = normal_loss(p_nrm, t_nrm)

                    for t_name, lt, retain in (("seg", l_seg, True), ("depth", l_dep, True), ("normal", l_nrm, False)):
                        lt.backward(retain_graph=retain)
                        gnorm = torch.sqrt(
                            sum((p.grad.float() ** 2).sum() for p in pyr_d if p.grad is not None) + 1e-12
                        )
                        for fg, p in zip(fused_gs, pyr_d):
                            if p.grad is not None:
                                fg.add_(p.grad.float() / (gnorm + 1e-6), alpha=1.0 / 3.0)
                                p.grad = None

                    active_pairs = [(p, fg.to(p.dtype)) for p, fg in zip(pyr, fused_gs) if p.requires_grad]
                    if active_pairs:
                        torch.autograd.backward([x[0] for x in active_pairs], [x[1] for x in active_pairs])

                    torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                    torch.nn.utils.clip_grad_norm_(bb_params, 2.0)
                    opt.step()

                sched.step()
                ep_l["seg"] += float(l_seg.detach().item())
                ep_l["depth"] += float(l_dep.detach().item())
                ep_l["normal"] += float(l_nrm.detach().item())

            if ep in (1, epochs // 2, epochs):
                print(
                    f"  [{arm_name} | {mode_tag}] ep {ep:02d}/{epochs} "
                    f"seg={ep_l['seg']/steps_per_ep:.3f} dep={ep_l['depth']/steps_per_ep:.3f} "
                    f"nrm={ep_l['normal']/steps_per_ep:.3f} ({time.time() - t_run:.1f}s)",
                    flush=True,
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
        metrics["elapsed_sec"] = round(time.time() - t_run, 1)
        print(f"  >>> [{arm_name} | {mode_tag}] TEST: {metrics}", flush=True)
        if arm_out_dir is not None:
            sub = arm_out_dir / mode_tag
            sub.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arm_name": f"{arm_name}_{mode_tag}",
                    "model_state_dict": _strip_compile_prefix(model.state_dict()),
                    "backbone_state_dict": _strip_compile_prefix(model.backbone.state_dict()),
                    "metrics": metrics,
                },
                sub / "last.pt",
            )
        return metrics, model

    m_e3, mod_e3 = _run_native_mtl("E3_frozen", joint=False)
    del mod_e3
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    torch.cuda.empty_cache()

    m_e4, mod_e4 = _run_native_mtl("E4_joint_bal", joint=True)
    if eval_zs:
        zs_eval, zs_e4 = _eval_stage2_zs(zs_eval, phis_path, stage1_ckpt, mod_e4.backbone, device)
        print(f"  [{arm_name} | E4_joint_bal] Zero-Shot: {zs_e4}", flush=True)
    else:
        zs_e4 = {}

    lat_bench = benchmark_fp16_latency(mod_e4, hw=(288, 384), batch_sizes=(1, 16), device=device)
    print(f"  [{arm_name} | Latency/FLOPs @ 288x384]: {lat_bench}", flush=True)

    del mod_e4
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    torch.cuda.empty_cache()

    res = {
        "E3_frozen": m_e3,
        "E4_joint_bal": m_e4,
        "delta_m_vs_E0_st_full_ft": {
            "E3_frozen": compute_delta_m(m_e3, E0_ST_FULL_FT_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")),
            "E4_joint_bal": compute_delta_m(m_e4, E0_ST_FULL_FT_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")),
        },
        "delta_m_vs_E0_init_frozen": {
            "E3_frozen": compute_delta_m(m_e3, E0_INIT_FROZEN_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")),
            "E4_joint_bal": compute_delta_m(m_e4, E0_INIT_FROZEN_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")),
        },
        "zero_shot": {
            "stage1_frozen": zs_s1,
            "E4_joint_bal": zs_e4,
        },
        "hybrid_latency_flops": lat_bench,
    }
    return res, zs_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 End-to-End Stage 1 -> Stage 2 Master Runner")
    parser.add_argument(
        "--session-group",
        type=str,
        required=True,
        choices=list(SESSION_GROUPS.keys()),
        help="s1 (v1.1+v1.2a), s2 (v1.2b/c/d sharing rolling windows), or s5_hybrid (v1.4a)",
    )
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated arm override")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--stage2-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=0, help="0=auto (128 if VRAM>=25GB else 64)")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (effective B = batch_size * grad_accum)")
    parser.add_argument("--lr-backbone", type=float, default=2e-4)
    parser.add_argument("--lr-adaptor", type=float, default=8e-4)
    parser.add_argument("--cache-mode", type=str, choices=["stripped_local", "rolling_window", "auto"], default="auto")
    parser.add_argument("--window-passes", type=int, default=5)
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/multi_teacher_distill/cache_v2")
    parser.add_argument("--phis-stats", type=str, default="")
    parser.add_argument("--local-cache-dir", type=str, default="", help="Default: $TMPDIR/stage1_local_cache")
    parser.add_argument("--win-cache-dir", type=str, default="", help="Default: $TMPDIR/stage1_win")
    parser.add_argument("--out-dir", type=str, default="/content/outputs_phase2")
    parser.add_argument("--drive-ckpt-dir", type=str, default="/content/drive/MyDrive/multi_teacher_distill/phase2_ckpts")
    parser.add_argument("--hybrid-arch", type=str, default="convnext_tiny.fb_in22k_ft_in1k_384")
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=0, help="0 = auto-discover all shard_XXX.tar >= start-shard")
    parser.add_argument("--decode-workers", type=int, default=6)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-eval-zs", action="store_true", help="Skip online CIFAR-10 / Pets-37 zero-shot eval (useful on offline servers)")
    parser.add_argument("--resume", action="store_true", help="Resume single-arm Stage-1 training from student_last.pt checkpoint")
    parser.add_argument("--skip-stage1", action="store_true", help="Reuse existing <out-dir>/<arm>/student_last.pt")
    parser.add_argument("--skip-stage2", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_compile = not args.no_compile
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(SESSION_GROUPS[args.session_group])
    for a in arms:
        if a not in TEACHER_PRESETS:
            raise ValueError(f"Unknown arm '{a}' in session group '{args.session_group}'")

    out_root = Path(args.out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    drive_root = Path(args.drive_dir).expanduser()
    phis_path = resolve_phis_stats_path(args.phis_stats, drive_root)

    backbone_factories: Optional[Dict[str, Callable[[], nn.Module]]] = None
    if args.session_group.startswith("s5_hybrid"):
        from hybrid_student import NativePyramidMTLModel, RADIOHybridStudent  # noqa: F401

        backbone_factories = {
            arm_name: (lambda arch=args.hybrid_arch: RADIOHybridStudent(arch=arch, pretrained=True, drop_path_rate=0.05))
            for arm_name in arms
        }

    # 1. Run Stage 1 (with shared window / stripped cache reuse across arms in this session group)
    zs_holder: Dict[str, Any] = {}
    if not args.skip_stage1:
        stage1_summary = run_stage1_training(
            arms=arms,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr_backbone=args.lr_backbone,
            lr_adaptor=args.lr_adaptor,
            cache_mode=args.cache_mode,
            window_passes=args.window_passes,
            drive_dir=args.drive_dir,
            phis_stats=str(phis_path),
            local_cache_dir=args.local_cache_dir,
            win_cache_dir=args.win_cache_dir,
            out_dir=args.out_dir,
            drive_ckpt_dir=args.drive_ckpt_dir,
            start_shard=args.start_shard,
            end_shard=args.end_shard,
            decode_workers=args.decode_workers,
            use_compile=use_compile,
            eval_zs=not args.no_eval_zs,
            seed=args.seed,
            backbone_factories=backbone_factories,
            zs_eval_holder=zs_holder,
            resume=args.resume,
        )
    else:
        stage1_summary = {
            "skipped": True,
            "arms": {a: {"ckpt_path": str(out_root / a / "student_last.pt")} for a in arms},
        }

    # 2. Immediately run NYUv2-MTL Stage 2 (`E3_frozen` + `E4_joint_bal`) + DualZeroShotEvaluator + Delta-m
    stage2_summary: Dict[str, Any] = {}
    if not args.skip_stage2:
        train_bank, test_bank = _load_nyuv2_banks(device=device)
        zs_eval: Optional[DualZeroShotEvaluator] = zs_holder.get("eval")
        eval_zs = not args.no_eval_zs

        for arm_name in arms:
            ckpt_path = stage1_summary["arms"][arm_name]["ckpt_path"]
            if not Path(ckpt_path).exists():
                raise FileNotFoundError(f"Missing Stage-1 checkpoint for {arm_name}: {ckpt_path}")

            print(f"\n=== Stage 2 Evaluation for {arm_name} (ckpt={ckpt_path}) ===", flush=True)
            arm_s2_dir = out_root / arm_name / "stage2"
            arm_s2_dir.mkdir(parents=True, exist_ok=True)

            if args.session_group.startswith("s5_hybrid"):
                s2_res, zs_eval = run_hybrid_stage2(
                    arm_name=arm_name,
                    stage1_ckpt=ckpt_path,
                    phis_path=phis_path,
                    hybrid_arch=args.hybrid_arch,
                    train_bank=train_bank,
                    test_bank=test_bank,
                    zs_eval=zs_eval,
                    epochs=args.stage2_epochs,
                    batch_size=16,
                    lr_head=1e-3,
                    lr_backbone=5e-5,
                    use_compile=use_compile,
                    seed=args.seed,
                    device=device,
                    arm_out_dir=arm_s2_dir,
                    eval_zs=eval_zs,
                )
            else:
                if eval_zs:
                    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    bb_s1 = RADIOViTSmall(pretrained=False, drop_path_rate=0.0).to(device).eval()
                    bb_s1.load_state_dict(ck["backbone_state_dict"], strict=True)
                    zs_eval, zs_s1 = _eval_stage2_zs(zs_eval, phis_path, ckpt_path, bb_s1, device)
                    print(f"  [{arm_name} | Stage-1 Frozen] Zero-Shot: {zs_s1}", flush=True)
                    del bb_s1
                    torch.cuda.empty_cache()
                else:
                    zs_s1 = {}

                m_e3 = train_vit_e3_frozen_fast(
                    arm_name=arm_name,
                    stage1_ckpt=ckpt_path,
                    train_bank=train_bank,
                    test_bank=test_bank,
                    epochs=args.stage2_epochs,
                    batch_size=16,
                    lr_head=1e-3,
                    use_compile=use_compile,
                    seed=args.seed,
                    device=device,
                    out_dir=arm_s2_dir / "E3_frozen",
                )

                r_e4 = train_phase0_joint_mtl(
                    arm_name=f"{arm_name}_E4_joint_bal",
                    stage1_ckpt=ckpt_path,
                    phis_stats_path=str(phis_path),
                    train_bank=train_bank,
                    test_bank=test_bank,
                    shared_neck=False,  # P0_B0: 3 independent LiteDPTHeads for strict 288x384 parity!
                    use_compile=use_compile,
                    nyu_anchor_weight=0.0,
                    replay_weight=0.0,
                    epochs=args.stage2_epochs,
                    batch_size=16,
                    lr_head=1e-3,
                    lr_backbone=5e-5,
                    seed=args.seed,
                    device=device,
                    out_dir=arm_s2_dir / "E4_joint_bal",
                )
                m_e4 = r_e4["metrics"]
                if eval_zs:
                    zs_eval, zs_e4 = _eval_stage2_zs(zs_eval, phis_path, ckpt_path, r_e4["model"].backbone, device)
                    print(f"  [{arm_name} | E4_joint_bal] Zero-Shot: {zs_e4}", flush=True)
                else:
                    zs_e4 = {}
                del r_e4
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
                torch.cuda.empty_cache()

                s2_res = {
                    "E3_frozen": m_e3,
                    "E4_joint_bal": m_e4,
                    "delta_m_vs_E0_st_full_ft": {
                        "E3_frozen": compute_delta_m(
                            m_e3, E0_ST_FULL_FT_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")
                        ),
                        "E4_joint_bal": compute_delta_m(
                            m_e4, E0_ST_FULL_FT_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")
                        ),
                    },
                    "delta_m_vs_E0_init_frozen": {
                        "E3_frozen": compute_delta_m(
                            m_e3, E0_INIT_FROZEN_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")
                        ),
                        "E4_joint_bal": compute_delta_m(
                            m_e4, E0_INIT_FROZEN_REF, ("seg_miou", "depth_absrel", "norm_mean_deg")
                        ),
                    },
                    "zero_shot": {
                        "stage1_frozen": zs_s1,
                        "E4_joint_bal": zs_e4,
                    },
                }

            stage2_summary[arm_name] = s2_res

    master = {
        "session_group": args.session_group,
        "arms": arms,
        "total_sec": round(time.time() - t_all, 1),
        "e0_st_full_ft_ref": E0_ST_FULL_FT_REF,
        "e0_init_frozen_ref": E0_INIT_FROZEN_REF,
        "stage1": stage1_summary,
        "stage2": stage2_summary,
    }
    summary_name = f"phase2_{args.session_group}_master_summary.json"
    local_summary = out_root / summary_name
    _atomic_write_text(local_summary, json.dumps(master, indent=2))
    mirror_dir = resolve_optional_mirror_dir(args.drive_ckpt_dir, out_root)
    if mirror_dir is not None:
        _atomic_copy_file(local_summary, mirror_dir / summary_name)

    print(f"\n=== Phase 2 ({args.session_group}) COMPLETE -> {local_summary} ===", flush=True)
    print(json.dumps(master, indent=2), flush=True)


if __name__ == "__main__":
    main()
