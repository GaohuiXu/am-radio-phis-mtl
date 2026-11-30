"""
v2 Step 1 Unified 12-Epoch COCO 1x Detection Trainer (Batch 1A & Batch 1B).

Supports all Step 1 arms with exact identical detection head (`LiteFPNAnchorFreeDetHead`,
P3-P5 128-ch, 1.305M params / 7.00G @ 384x512), unified 12-epoch 1x cosine schedule,
per-epoch Drive checkpoint mirroring + automatic `--resume`, periodic 2,500-img held-out
diagnostics, and ONE final official COCO `val2017` (5,000 imgs) evaluation strictly on `last.pt`.

Supported `--arm` choices:
  Batch 1A (Frozen backbone — zero dense-task conflict):
    - `D0_in_frozen`  : timm ConvNeXt-Tiny (IN22k->1k_384) 100% frozen @ 384x512
    - `D1_3t_frozen`  : Drive `v1_4a_hybrid_3t` 100% frozen @ 384x512
    - `D1_5t_frozen`  : Drive `v1_4a_hybrid_5t` 100% frozen @ 384x512
  Batch 1B (Unfrozen / Joint 4-in-1 / Resolution sweep):
    - `D0_in_ft`      : timm ConvNeXt-Tiny single-task full-FT upper bound @ 384x512
    - `D3_joint_shared`: Drive `v1_4a_hybrid_5t` true single-pass 4-in-1 (COCO Det +
                         NYUv2 Dense @ 1:4 cadence, 1-bwd GradNorm, optional `--use-lora`
                         shared Full-Block mlp.fc1/fc2 LoRA!) @ 384x512
    - `D2_res_288`    : Resolution sweep @ 288x384 (select `--init-source {in22k,5t}` & `--freeze-bb`)
    - `D2_res_480`    : Resolution sweep @ 480x640

Engineering speedups validated from Step 0 (V0-C2):
  1. 16-connection HTTP Range parallel COCO download (~2 min vs 26 min curl).
  2. Compiles ONLY fixed-shape backbone+FPN forward (keeps dynamic GT `compute_loss` eager).
  3. Auto batch size scaled to GPU VRAM (`B=64` on A100/H100, `B=48` frozen / `B=32` unfrozen on L4)
     with sqrt-LR scaling anchored to `B_ref=32` for AdamW stability.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

for p in ("/content", str(Path(__file__).resolve().parent.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_student import NativePyramidMTLModel, RADIOHybridStudent
from phase0_fast_mtl import GPUNYUv2Bank
from stage2_mtl import NYUv2MetricTracker, depth_loss, normal_loss, seg_loss
from student_radio_v2 import _strip_compile_prefix
from train_stage2 import NYUv2MTLDataset, seed_everything
from v2_code.coco_fast_io import (
    COCODetDataset,
    collate_det,
    evaluate_coco_split,
    get_coco_train_heldout_split,
    prepare_coco2017,
)
from v2_code.convnext_lora import count_lora_params, inject_convnext_lora, merge_convnext_lora_
from v2_code.det_head import LiteFCOSDetector, Shared4In1Model


CONVNEXT_ARCH = "convnext_tiny.fb_in22k_ft_in1k_384"

ARM_PRESETS: Dict[str, Dict[str, Any]] = {
    "D0_in_frozen": {"hw": (384, 512), "init": "in22k", "freeze_bb": True, "joint_nyu": False},
    "D1_3t_frozen": {"hw": (384, 512), "init": "3t", "freeze_bb": True, "joint_nyu": False},
    "D1_5t_frozen": {"hw": (384, 512), "init": "5t", "freeze_bb": True, "joint_nyu": False},
    "D0_in_ft": {"hw": (384, 512), "init": "in22k", "freeze_bb": False, "joint_nyu": False},
    "D3_joint_shared": {"hw": (384, 512), "init": "5t", "freeze_bb": False, "joint_nyu": True},
    "D2_res_288": {"hw": (288, 384), "init": "5t", "freeze_bb": False, "joint_nyu": True},
    "D2_res_480": {"hw": (480, 640), "init": "5t", "freeze_bb": False, "joint_nyu": True},
}


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _mirror_to_drive(src: Path, drive_dir: Optional[Path]) -> None:
    if drive_dir is None or not src.exists():
        return
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        dst = drive_dir / src.name
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except Exception as exc:
        print(f"  [Warn] Drive mirror failed for {src.name}: {exc}", flush=True)


def _create_adamw(param_groups: List[Dict[str, Any]]) -> torch.optim.AdamW:
    try:
        return torch.optim.AdamW(param_groups, fused=True)
    except Exception:
        return torch.optim.AdamW(param_groups)


def _auto_batch_size(vram_gb: float, hw: Tuple[int, int], freeze_bb: bool, joint_nyu: bool) -> int:
    if vram_gb >= 70.0:  # H100 80GB / A100 80GB
        if hw == (480, 640) and not freeze_bb:
            return 48 if not joint_nyu else 32
        return 64
    if vram_gb >= 35.0:  # A100 40GB
        if hw == (480, 640) and not freeze_bb:
            return 32 if not joint_nyu else 24
        return 64 if freeze_bb else 48
    # L4 24GB
    if freeze_bb:
        return 32 if hw == (480, 640) else 48
    if hw == (480, 640):
        return 16
    return 24 if joint_nyu else 32


class _PyrOnly(nn.Module):
    """Fixed-shape backbone pyramid wrapper safe for torch.compile under torch.no_grad()."""

    def __init__(self, backbone: RADIOHybridStudent):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        raw = self.backbone.forward_backbone(x, return_pyramid=True, only_pyramid=True)
        return tuple(raw["pyramid"])  # type: ignore[arg-type]


class _CompiledDetForward(nn.Module):
    """Fixed-shape backbone + FPN head forward wrapper safe for torch.compile."""

    def __init__(self, backbone: RADIOHybridStudent, det_head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.det_head = det_head

    def forward(self, x: torch.Tensor):
        pyr = self.backbone.forward_backbone(x, return_pyramid=True, only_pyramid=True)["pyramid"]
        return self.det_head(pyr)


def _load_backbone(init_source: str, drive_root: Path, device: str) -> Tuple[RADIOHybridStudent, str]:
    if init_source == "in22k":
        bb = RADIOHybridStudent(arch=CONVNEXT_ARCH, pretrained=True, drop_path_rate=0.05).to(device)
        return bb, f"timm_pretrained:{CONVNEXT_ARCH}"

    ckpt_map = {
        "3t": drive_root / "phase2_ckpts" / "v1_4a_hybrid_3t" / "student_last.pt",
        "5t": drive_root / "phase2_ckpts" / "v1_4a_hybrid_5t" / "student_last.pt",
    }
    ckpt_p = ckpt_map[init_source]
    assert ckpt_p.exists(), f"Required Drive Stage-1 checkpoint missing: {ckpt_p}"
    bb = RADIOHybridStudent(arch=CONVNEXT_ARCH, pretrained=False, drop_path_rate=0.05).to(device)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    bb.load_state_dict(ck["backbone_state_dict"], strict=True)
    return bb, str(ckpt_p)


def run_arm(
    arm: str,
    coco_root: Path,
    out_root: Path,
    drive_root: Path,
    epochs: int = 12,
    batch_size_override: int = 0,
    workers: int = 8,
    base_lr_head: float = 1.2e-3,
    base_lr_bb: float = 1.0e-4,
    nyu_cadence: int = 4,
    nyu_batch_size: int = 16,
    use_lora: bool = False,
    lora_rank: int = 16,
    use_compile: bool = True,
    freeze_override: Optional[bool] = None,
    joint_override: Optional[bool] = None,
    init_override: Optional[str] = None,
    seed: int = 42,
    resume: bool = True,
    coco_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train & evaluate one complete Step 1 arm cleanly."""
    assert arm in ARM_PRESETS, f"Unknown arm {arm}; choose from {list(ARM_PRESETS)}"
    cfg = dict(ARM_PRESETS[arm])
    if freeze_override is not None:
        cfg["freeze_bb"] = freeze_override
    if joint_override is not None:
        cfg["joint_nyu"] = joint_override
    if init_override is not None:
        cfg["init"] = init_override

    hw: Tuple[int, int] = cfg["hw"]
    freeze_bb: bool = cfg["freeze_bb"]
    joint_nyu: bool = cfg["joint_nyu"]
    init_source: str = cfg["init"]
    device = "cuda"

    arm_tag = f"{arm}_lora_r{lora_rank}" if (use_lora and not freeze_bb) else arm
    arm_out = out_root / arm_tag
    arm_out.mkdir(parents=True, exist_ok=True)
    drive_arm = drive_root / "v2_step1" / arm_tag if drive_root.exists() else None
    summary_path = arm_out / "summary.json"
    ckpt_latest_local = arm_out / "latest_ckpt.pt"
    ckpt_last_local = arm_out / "last.pt"

    # Skip cleanly if already completed in local or Drive
    if resume:
        for cand in (summary_path, (drive_arm / "summary.json") if drive_arm is not None else None):
            if cand is not None and cand.exists():
                try:
                    prev = json.loads(cand.read_text(encoding="utf-8"))
                    if prev.get("status") == "completed" and "official_coco_val2017_last_pt" in prev:
                        print(f"[Step1] Arm {arm_tag} already completed ({cand}); skipping!", flush=True)
                        if cand != summary_path:
                            _atomic_write_json(summary_path, prev)
                        return prev
                except Exception:
                    pass

    seed_everything(seed)
    t_arm = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bs = batch_size_override if batch_size_override > 0 else _auto_batch_size(vram_gb, hw, freeze_bb, joint_nyu)
    lr_scale = math.sqrt(float(bs) / 32.0)
    lr_head = base_lr_head * lr_scale
    lr_bb = base_lr_bb * lr_scale

    print(
        f"\n=================================================================\n"
        f"[Step1] Starting arm={arm_tag} | hw={hw} | init={init_source} | "
        f"freeze_bb={freeze_bb} | joint_nyu={joint_nyu} (1:{nyu_cadence}) | "
        f"use_lora={use_lora} | B={bs} | lr_head={lr_head:.2e} | lr_bb={lr_bb:.2e}\n"
        f"=================================================================",
        flush=True,
    )

    # Load or reuse parsed COCO metadata
    if coco_cache is None:
        coco_cache = {}
    if "train_json" not in coco_cache:
        ann_tr = coco_root / "annotations" / "instances_train2017.json"
        ann_va = coco_root / "annotations" / "instances_val2017.json"
        coco_cache["train_json"] = json.loads(ann_tr.read_text(encoding="utf-8"))
        coco_cache["val_json"] = json.loads(ann_va.read_text(encoding="utf-8"))
        coco_cache["train_ids"], coco_cache["heldout_ids"] = get_coco_train_heldout_split(
            coco_cache["train_json"], n_heldout=2500, seed=42
        )
        from pycocotools.coco import COCO

        coco_cache["coco_gt_train"] = COCO(str(ann_tr))
        coco_cache["coco_gt_val"] = COCO(str(ann_va))

    train_ds = COCODetDataset(
        coco_root / "train2017", coco_cache["train_json"], coco_cache["train_ids"], out_hw=hw, is_train=True
    )
    heldout_ds = COCODetDataset(
        coco_root / "train2017", coco_cache["train_json"], coco_cache["heldout_ids"], out_hw=hw, is_train=False
    )
    val2017_ds = COCODetDataset(
        coco_root / "val2017", coco_cache["val_json"], None, out_hw=hw, is_train=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(workers > 0),
        prefetch_factor=2 if workers > 0 else None,
        collate_fn=collate_det,
    )
    heldout_loader = DataLoader(
        heldout_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=min(workers, 6),
        pin_memory=True,
        collate_fn=collate_det,
    )
    val2017_loader = DataLoader(
        val2017_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=min(workers, 6),
        pin_memory=True,
        collate_fn=collate_det,
    )

    # Optional NYUv2 GPU-resident bank for D3_joint_shared
    nyu_tr_bank: Optional[GPUNYUv2Bank] = None
    nyu_te_bank: Optional[GPUNYUv2Bank] = None
    if joint_nyu:
        from datasets import load_dataset

        nyu = load_dataset("tanganke/nyuv2")
        test_key = "val" if "val" in nyu else "test"
        nyu_tr_bank = GPUNYUv2Bank(NYUv2MTLDataset(nyu["train"], is_train=True, out_hw=hw).samples, device=device)
        nyu_te_bank = GPUNYUv2Bank(NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=hw).samples, device=device)
        print(f"  [NYUv2-Joint] GPU bank ready @ {hw}: train={nyu_tr_bank.n}, test={nyu_te_bank.n}", flush=True)

    # Build model
    backbone, ckpt_src = _load_backbone(init_source, drive_root, device)
    lora_info: Optional[Dict[str, Any]] = None
    if joint_nyu:
        mtl_m = NativePyramidMTLModel(backbone=backbone, mid_dim=128, normal_mid_dim=96, use_edge_refine=True).to(device)
        model: nn.Module = Shared4In1Model(mtl_model=mtl_m, num_classes=80, det_channels=128, det_convs=2).to(device)
    else:
        model = LiteFCOSDetector(backbone=backbone, num_classes=80, feat_channels=128, num_convs=2).to(device)

    if freeze_bb:
        for p in backbone.parameters():
            p.requires_grad_(False)
        backbone.eval()
    elif use_lora:
        adapted = inject_convnext_lora(backbone, rank=lora_rank, alpha=float(lora_rank * 2))
        lora_info = {"num_adapted_layers": len(adapted), **count_lora_params(backbone)}
        print(f"  [LoRA] Injected ConvNeXt MLP LoRA: {lora_info}", flush=True)

    # Build optimizer parameter groups
    det_params = list(model.det_head.parameters())  # type: ignore[attr-defined]
    param_groups: List[Dict[str, Any]] = [{"params": det_params, "lr": lr_head, "weight_decay": 1e-4}]
    group_is_bb: List[bool] = [False]
    if joint_nyu:
        dense_dec_params = [
            p for n, p in model.mtl.named_parameters() if not n.startswith("backbone.") and p.requires_grad  # type: ignore[attr-defined]
        ]
        param_groups.append({"params": dense_dec_params, "lr": 1e-3, "weight_decay": 1e-4})
        group_is_bb.append(False)
    if not freeze_bb:
        bb_train_params = [p for p in backbone.parameters() if p.requires_grad]
        param_groups.append({
            "params": bb_train_params,
            "lr": (lr_head * 0.5) if use_lora else lr_bb,
            "weight_decay": 1e-4 if use_lora else 0.05,
        })
        group_is_bb.append(True)

    opt = _create_adamw(param_groups)
    steps_per_ep = len(train_loader)
    total_steps = epochs * steps_per_ep
    warmup_steps = min(500, max(50, steps_per_ep // 4))

    def _lr_head_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lr_bb_fn(step: int) -> float:
        # Hold backbone LR at 0 during head warmup so random heads align before updating pretrained weights
        if step < warmup_steps:
            return 0.0
        bb_warm_end = min(total_steps, warmup_steps * 2)
        if step < bb_warm_end:
            return float(step - warmup_steps + 1) / float(max(1, bb_warm_end - warmup_steps))
        prog = (step - bb_warm_end) / float(max(1, total_steps - bb_warm_end))
        prog = min(1.0, max(0.0, prog))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, [_lr_bb_fn if is_bb else _lr_head_fn for is_bb in group_is_bb]
    )

    # Effective NYUv2 cadence & scale-matched gradient weight (keeps constant 1:4 cumulative dense:det ratio across A100/L4)
    eff_nyu_cadence = nyu_cadence
    if joint_nyu and nyu_cadence == 4 and bs <= 24:
        eff_nyu_cadence = 6
    nyu_grad_weight = 0.25 * float(eff_nyu_cadence)
    if joint_nyu:
        print(
            f"  [NYUv2-Joint] eff_cadence=1:{eff_nyu_cadence} (~{int(total_steps / eff_nyu_cadence * nyu_batch_size / max(1, nyu_tr_bank.n))} NYU ep), "
            f"scale-matched dense_grad_weight={nyu_grad_weight:.2f}x det_gn (target 1:4 cumulative backbone share)",
            flush=True,
        )

    # Automatic resume from Drive or local latest_ckpt.pt
    start_ep = 1
    history: List[Dict[str, Any]] = []
    if resume:
        resume_src: Optional[Path] = None
        if ckpt_latest_local.exists():
            resume_src = ckpt_latest_local
        elif drive_arm is not None and (drive_arm / "latest_ckpt.pt").exists():
            resume_src = drive_arm / "latest_ckpt.pt"
        if resume_src is not None:
            print(f"  [Resume] Restoring from {resume_src}...", flush=True)
            ck_r = torch.load(resume_src, map_location="cpu", weights_only=False)
            model.load_state_dict(ck_r["model_state_dict"], strict=True)
            opt.load_state_dict(ck_r["optimizer_state_dict"])
            sched.load_state_dict(ck_r["scheduler_state_dict"])
            start_ep = int(ck_r["epoch"]) + 1
            history = list(ck_r.get("history", []))
            print(f"  [Resume] Resumed at epoch {start_ep}/{epochs} ({len(history)} epochs done).", flush=True)

    # Compile ONLY fixed-shape forward (keeps dynamic GT loss eager -> zero recompilations!)
    bb_pyr_raw = _PyrOnly(backbone)
    bb_pyr_fn: nn.Module = torch.compile(bb_pyr_raw, mode="default") if (use_compile and freeze_bb) else bb_pyr_raw
    det_fwd_raw = _CompiledDetForward(backbone, model.det_head)  # type: ignore[attr-defined]
    det_fwd: nn.Module = (
        torch.compile(det_fwd_raw, mode="default") if (use_compile and not freeze_bb and not joint_nyu) else det_fwd_raw
    )

    amp_dtype = torch.bfloat16
    eval_epochs = {1, 4, 8, epochs}
    nyu_step_counter = 0

    for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        torch.cuda.reset_peak_memory_stats()

        model.train()
        if freeze_bb:
            backbone.eval()

        loss_det_sum = 0.0
        loss_cls_sum = 0.0
        loss_box_sum = 0.0
        loss_ctr_sum = 0.0
        loss_dense_sum = 0.0
        det_gn_sum = 0.0
        nyu_gn_sum = 0.0
        n_dense_steps = 0
        n_steps = 0

        for step, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            if not joint_nyu:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    if freeze_bb:
                        with torch.no_grad():
                            pyr = list(bb_pyr_fn(imgs))
                        cls_o, reg_o, ctr_o = model.det_head(pyr)  # type: ignore[attr-defined]
                    else:
                        cls_o, reg_o, ctr_o = det_fwd(imgs)
                    losses = model.det_head.compute_loss(cls_o, reg_o, ctr_o, targets, hw)  # type: ignore[attr-defined]
                losses["loss_total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                l_tot_v = float(losses["loss_total"].detach().item())
                l_cls_v = float(losses["loss_cls"].item())
                l_box_v = float(losses["loss_box"].item())
                l_ctr_v = float(losses["loss_ctr"].item())
            else:
                # D3_joint_shared: COCO detection every step + NYUv2 dense at 1:eff_nyu_cadence with scale-matched 1-bwd GradNorm
                do_nyu = (nyu_tr_bank is not None) and (step % eff_nyu_cadence == 0)
                if not do_nyu:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        pyr_d = model.mtl.forward_pyramid(imgs)  # type: ignore[attr-defined]
                        cls_o, reg_o, ctr_o = model.det_head(pyr_d)  # type: ignore[attr-defined]
                        losses = model.det_head.compute_loss(cls_o, reg_o, ctr_o, targets, hw)  # type: ignore[attr-defined]
                    losses["loss_total"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    opt.step()
                    l_tot_v = float(losses["loss_total"].detach().item())
                    l_cls_v = float(losses["loss_cls"].item())
                    l_box_v = float(losses["loss_box"].item())
                    l_ctr_v = float(losses["loss_ctr"].item())
                else:
                    assert nyu_tr_bank is not None
                    # 1. COCO Det forward + backward at NATURAL gradient scale (no discontinuity vs non-NYU steps!)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        pyr_coco = model.mtl.forward_pyramid(imgs)  # type: ignore[attr-defined]
                    pyr_coco_d = [p.detach().requires_grad_(True) for p in pyr_coco]
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        cls_o, reg_o, ctr_o = model.det_head(pyr_coco_d)  # type: ignore[attr-defined]
                        losses = model.det_head.compute_loss(cls_o, reg_o, ctr_o, targets, hw)  # type: ignore[attr-defined]
                    losses["loss_total"].backward()
                    l_tot_v = float(losses["loss_total"].detach().item())
                    l_cls_v = float(losses["loss_cls"].item())
                    l_box_v = float(losses["loss_box"].item())
                    l_ctr_v = float(losses["loss_ctr"].item())
                    det_gn = torch.sqrt(
                        sum((p.grad.float() ** 2).sum() for p in pyr_coco_d if p.grad is not None) + 1e-12
                    ).detach()
                    det_grads = [
                        p.grad.to(orig.dtype)
                        for p, orig in zip(pyr_coco_d, pyr_coco)
                        if p.grad is not None and orig.requires_grad
                    ]
                    det_tensors = [orig for p, orig in zip(pyr_coco_d, pyr_coco) if p.grad is not None and orig.requires_grad]
                    if det_tensors:
                        torch.autograd.backward(det_tensors, det_grads)
                    # Free COCO graph & activations BEFORE NYUv2 forward/backward to protect L4 24GB VRAM!
                    del pyr_coco, pyr_coco_d, cls_o, reg_o, ctr_o, losses, det_tensors, det_grads

                    # 2. NYUv2 Dense 1-bwd GradNorm across {seg, depth, normal}, scaled to nyu_grad_weight * det_gn
                    nyu_idx = torch.randint(0, nyu_tr_bank.n, (nyu_batch_size,), device=device)
                    nyu_b = nyu_tr_bank.sample_batch(nyu_idx, augment=True)
                    nyu_x = nyu_b["image"]
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        pyr_nyu = model.mtl.forward_pyramid(nyu_x)  # type: ignore[attr-defined]
                    pyr_nyu_d = [p.detach().requires_grad_(True) for p in pyr_nyu]
                    fused_gs = [torch.zeros_like(p, dtype=torch.float32) for p in pyr_nyu]
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        p_seg, p_dep, p_nrm = model.mtl.decode_from_pyramid(pyr_nyu_d, nyu_x, hw)  # type: ignore[attr-defined]
                        l_seg = seg_loss(p_seg, nyu_b["seg"])
                        l_dep = depth_loss(p_dep, nyu_b["depth"])
                        l_nrm = normal_loss(p_nrm, nyu_b["normal"])
                    raw_nyu_gn_avg = 0.0
                    for lt, retain in ((l_seg, True), (l_dep, True), (l_nrm, False)):
                        lt.backward(retain_graph=retain)
                        gn = torch.sqrt(
                            sum((p.grad.float() ** 2).sum() for p in pyr_nyu_d if p.grad is not None) + 1e-12
                        )
                        raw_nyu_gn_avg += float(gn.detach().item()) / 3.0
                        for fg, p in zip(fused_gs, pyr_nyu_d):
                            if p.grad is not None:
                                fg.add_(p.grad.float() / (gn + 1e-6), alpha=1.0 / 3.0)
                                p.grad = None
                    fused_norm = torch.sqrt(sum((fg ** 2).sum() for fg in fused_gs) + 1e-12)
                    target_nyu_norm = nyu_grad_weight * det_gn.clamp(min=1e-4, max=20.0)
                    nyu_scale = target_nyu_norm / (fused_norm + 1e-6)
                    active_nyu = [(p, (fg * nyu_scale).to(p.dtype)) for p, fg in zip(pyr_nyu, fused_gs) if p.requires_grad]
                    if active_nyu:
                        torch.autograd.backward([x[0] for x in active_nyu], [x[1] for x in active_nyu])

                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    opt.step()
                    loss_dense_sum += float((l_seg + l_dep + l_nrm).detach().item())
                    det_gn_sum += float(det_gn.item())
                    nyu_gn_sum += raw_nyu_gn_avg
                    n_dense_steps += 1
                    nyu_step_counter += 1
                    del pyr_nyu, pyr_nyu_d, fused_gs, active_nyu, p_seg, p_dep, p_nrm, l_seg, l_dep, l_nrm

            sched.step()
            loss_det_sum += l_tot_v
            loss_cls_sum += l_cls_v
            loss_box_sum += l_box_v
            loss_ctr_sum += l_ctr_v
            n_steps += 1

            if step % max(1, steps_per_ep // 4) == 0 or step == steps_per_ep:
                dt = time.time() - t_ep
                ips = (step * bs) / max(0.1, dt)
                lr_cur = opt.param_groups[0]["lr"]
                extra = f" | dense={loss_dense_sum/max(1,n_dense_steps):.3f}" if n_dense_steps > 0 else ""
                print(
                    f"  [{arm_tag} ep {ep:02d}/{epochs}] step {step:4d}/{steps_per_ep} | "
                    f"loss={loss_det_sum/n_steps:.3f} (cls={loss_cls_sum/n_steps:.2f} "
                    f"box={loss_box_sum/n_steps:.2f} ctr={loss_ctr_sum/n_steps:.2f}){extra} | "
                    f"lr={lr_cur:.2e} | {ips:.1f} img/s | {dt:.1f}s",
                    flush=True,
                )

        torch.cuda.synchronize()
        ep_sec = time.time() - t_ep
        ep_ips = (n_steps * bs) / max(0.1, ep_sec)
        peak_vram = torch.cuda.max_memory_allocated() / 1e9

        ep_rec: Dict[str, Any] = {
            "epoch": ep,
            "train_loss": round(loss_det_sum / max(1, n_steps), 4),
            "train_cls": round(loss_cls_sum / max(1, n_steps), 4),
            "train_box": round(loss_box_sum / max(1, n_steps), 4),
            "train_ctr": round(loss_ctr_sum / max(1, n_steps), 4),
            "epoch_sec": round(ep_sec, 1),
            "img_per_sec": round(ep_ips, 1),
            "peak_vram_gb": round(peak_vram, 2),
        }
        if n_dense_steps > 0:
            ep_rec["train_dense_loss"] = round(loss_dense_sum / n_dense_steps, 4)
            ep_rec["mean_det_pyr_gn"] = round(det_gn_sum / n_dense_steps, 4)
            ep_rec["mean_nyu_pyr_gn_raw"] = round(nyu_gn_sum / n_dense_steps, 4)

        if ep in eval_epochs:
            ho_m = evaluate_coco_split(
                model,
                heldout_loader,
                coco_cache["coco_gt_train"],
                coco_cache["heldout_ids"],
                train_ds.contig_to_cat_id,
                hw,
                device=device,
            )
            ep_rec["heldout_2500"] = ho_m
            print(
                f"  >>> [{arm_tag} ep {ep:02d}] HELD-OUT 2500: "
                f"AP={ho_m['AP']:.2f} AP50={ho_m['AP50']:.2f} AP_S={ho_m['AP_S']:.2f} "
                f"person_AP={ho_m['person_AP']:.2f} ({ho_m['eval_sec']}s)",
                flush=True,
            )

        history.append(ep_rec)

        # Save per-epoch resumable checkpoint locally + mirror to Drive
        torch.save(
            {
                "arm": arm_tag,
                "epoch": ep,
                "hw": list(hw),
                "model_state_dict": _strip_compile_prefix(model.state_dict()),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "history": history,
            },
            ckpt_latest_local,
        )
        _mirror_to_drive(ckpt_latest_local, drive_arm)
        _atomic_write_json(summary_path, {"arm": arm_tag, "status": f"running_ep_{ep}", "history": history})
        _mirror_to_drive(summary_path, drive_arm)

    # Final ONE-SHOT official COCO val2017 (5,000 images) evaluation strictly on last.pt!
    print(f"\n  [{arm_tag}] Running FINAL official COCO val2017 (5,000 imgs) eval on last.pt...", flush=True)
    val2017_ids = sorted(im["id"] for im in coco_cache["val_json"]["images"])
    val2017_metrics = evaluate_coco_split(
        model,
        val2017_loader,
        coco_cache["coco_gt_val"],
        val2017_ids,
        val2017_ds.contig_to_cat_id,
        hw,
        device=device,
    )
    print(f"  >>> [{arm_tag}] OFFICIAL COCO val2017 (last.pt): {json.dumps(val2017_metrics)}", flush=True)

    # Optional NYUv2 dense evaluation for D3_joint_shared
    nyu_test_metrics: Optional[Dict[str, Any]] = None
    if joint_nyu and nyu_te_bank is not None:
        model.eval()
        tracker = NYUv2MetricTracker(num_classes=13)
        with torch.no_grad():
            for start in range(0, nyu_te_bank.n, nyu_batch_size):
                idx = torch.arange(start, min(start + nyu_batch_size, nyu_te_bank.n), device=device)
                b = nyu_te_bank.sample_batch(idx, augment=False)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    p_seg, p_dep, p_nrm = model.mtl(b["image"])  # type: ignore[attr-defined]
                tracker.update_seg(p_seg, b["seg"])
                tracker.update_depth(p_dep, b["depth"])
                tracker.update_normal(p_nrm, b["normal"])
        nyu_test_metrics = tracker.compute()
        print(f"  >>> [{arm_tag}] OFFICIAL NYUv2 TEST ({hw}): {nyu_test_metrics}", flush=True)

    # If LoRA was used, verify lossless static merge on a deepcopy or save merged state cleanly
    lora_merged_layers = 0
    if use_lora and not freeze_bb:
        lora_merged_layers = len(merge_convnext_lora_(backbone))
        print(f"  [LoRA] Statically merged {lora_merged_layers} layers into ConvNeXt-Tiny backbone!", flush=True)

    # Save clean inference last.pt (without optimizer bloat) to local & Drive
    final_summary: Dict[str, Any] = {
        "arm": arm_tag,
        "status": "completed",
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(vram_gb, 2),
        "hw": list(hw),
        "init_source": ckpt_src,
        "freeze_bb": freeze_bb,
        "joint_nyu": joint_nyu,
        "nyu_cadence": eff_nyu_cadence if joint_nyu else None,
        "nyu_grad_weight": round(nyu_grad_weight, 3) if joint_nyu else None,
        "use_lora": use_lora,
        "lora_info": lora_info,
        "lora_merged_layers": lora_merged_layers,
        "epochs": epochs,
        "batch_size": bs,
        "lr_head": round(lr_head, 6),
        "lr_bb": round(lr_bb, 6) if not freeze_bb else 0.0,
        "seed": seed,
        "train_nonempty_imgs": len(train_ds),
        "steps_per_epoch": steps_per_ep,
        "official_coco_val2017_last_pt": val2017_metrics,
        "official_nyuv2_test_last_pt": nyu_test_metrics,
        "history": history,
        "total_elapsed_sec": round(time.time() - t_arm, 1),
    }

    torch.save(
        {
            "arm": arm_tag,
            "hw": list(hw),
            "model_state_dict": _strip_compile_prefix(model.state_dict()),
            "backbone_state_dict": _strip_compile_prefix(backbone.state_dict()),
            "det_head_state_dict": _strip_compile_prefix(model.det_head.state_dict()),  # type: ignore[attr-defined]
            "val2017_metrics": val2017_metrics,
            "nyuv2_metrics": nyu_test_metrics,
        },
        ckpt_last_local,
    )
    _atomic_write_json(summary_path, final_summary)
    _mirror_to_drive(ckpt_last_local, drive_arm)
    _mirror_to_drive(summary_path, drive_arm)

    # Clean up large latest_ckpt.pt locally (keep last.pt!) after completion
    ckpt_latest_local.unlink(missing_ok=True)
    del model, det_fwd, opt, sched
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return final_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Step 1 Unified COCO 1x Detection Trainer")
    parser.add_argument("--arms", type=str, required=True, help="Comma-separated arms, e.g. D1_5t_frozen,D1_3t_frozen")
    parser.add_argument("--out-dir", type=str, default="/content/v2_step1_det_out")
    parser.add_argument("--coco-root", type=str, default="/content/coco2017")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/multi_teacher_distill")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto-scale by GPU VRAM")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-lr-head", type=float, default=1.2e-3)
    parser.add_argument("--base-lr-bb", type=float, default=1.0e-4)
    parser.add_argument("--nyu-cadence", type=int, default=4)
    parser.add_argument("--nyu-batch-size", type=int, default=16)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--freeze-override", type=int, default=-1, help="-1=preset, 0=unfrozen, 1=frozen")
    parser.add_argument("--joint-override", type=int, default=-1, help="-1=preset, 0=det-only, 1=joint-nyu")
    parser.add_argument("--init-override", type=str, default="", help="in22k|3t|5t")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    coco_root = Path(args.coco_root).expanduser()
    out_root = Path(args.out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    drive_root = Path(args.drive_root).expanduser()
    drive_coco_cache = drive_root / "coco2017_zips" if (drive_root / "coco2017_zips").exists() else None

    prep_timings = prepare_coco2017(coco_root, include_val=True, drive_cache_dir=drive_coco_cache, num_workers=16)
    print(f"[Step1] COCO 2017 prepared: {prep_timings}", flush=True)

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    master: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "coco_prep_timings": prep_timings,
        "arms": {},
    }
    coco_cache: Dict[str, Any] = {}
    master_path = out_root / f"step1_det_master_{'_'.join(arm_list)}.json"
    drive_master_dir = drive_root / "v2_step1" if drive_root.exists() else None

    f_ov = None if args.freeze_override < 0 else bool(args.freeze_override)
    j_ov = None if args.joint_override < 0 else bool(args.joint_override)
    i_ov = args.init_override.strip() or None

    for arm in arm_list:
        res = run_arm(
            arm=arm,
            coco_root=coco_root,
            out_root=out_root,
            drive_root=drive_root,
            epochs=args.epochs,
            batch_size_override=args.batch_size,
            workers=args.workers,
            base_lr_head=args.base_lr_head,
            base_lr_bb=args.base_lr_bb,
            nyu_cadence=args.nyu_cadence,
            nyu_batch_size=args.nyu_batch_size,
            use_lora=args.use_lora,
            lora_rank=args.lora_rank,
            use_compile=not args.no_compile,
            freeze_override=f_ov,
            joint_override=j_ov,
            init_override=i_ov,
            seed=args.seed,
            resume=not args.no_resume,
            coco_cache=coco_cache,
        )
        master["arms"][res["arm"]] = res
        master["total_elapsed_sec"] = round(time.time() - t_all, 1)
        _atomic_write_json(master_path, master)
        _mirror_to_drive(master_path, drive_master_dir)

    print(f"\n=== Step 1 Detection Batch COMPLETE ({master['total_elapsed_sec']}s) -> {master_path} ===", flush=True)


if __name__ == "__main__":
    main()
