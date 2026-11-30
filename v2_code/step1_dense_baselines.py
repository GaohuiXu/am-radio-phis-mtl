"""
v2 Step 1 Batch 1A — Same-Architecture ConvNeXt-Tiny Dense Baselines & H2 Native High-Res Dense Scaling.

Runs four strictly separated, scientifically clean measurements:
  1. `E0_init_frozen_convnext` (@288x384, tanganke/nyuv2, 60 ep, exact Phase 2 parity):
       timm `convnext_tiny.fb_in22k_ft_in1k_384` (100% frozen) + `NativePyramidMTLModel`.
  2. `E0_st_convnext` (@288x384, tanganke/nyuv2, 60 ep x 3 independent single-task models):
       3 independent `convnext_tiny.fb_in22k_ft_in1k_384` + `NativeFPNEdgeNeck` + `ProgressiveTaskHead`
       for Seg / Depth / Normal (5-ep frozen warmup -> full-FT lr_bb=5e-5, lr_head=1e-3).
       Eliminates the cross-architecture ViT-S vs ConvNeXt-Tiny Delta-m caveat flagged in R2!
  3. `nyuv2_384x512_5t` (`v1_4a_hybrid_5t` E3_frozen + E4_joint_bal @ 384x512, 60 ep):
       Explicitly tagged `upsampled_from_native_288x384: true`; serves as the exact same-res
       single-domain dense ceiling for Step 1 `D3_joint_shared @ 384x512`.
  4. H2 Native High-Resolution Dense Scaling (`288x384` vs `384x512` vs `480x640`, `v1_4a_hybrid_5t`):
       (4a) Native `480x640` NYUv2 Depth (`sayakpaul/nyu_depth_v2` Parquet `refs/convert/parquet`,
            3,100 train / 654 official Eigen test): predictions upsampled back to NATIVE `480x640` GT;
            strictly reports BOTH Metric (unaligned) and Per-Image Median-Aligned metrics separately!
       (4b) Native High-Res ADE20K 150-Class Semantic Seg (`ADEChallengeData2016.zip`, deterministic
            4,000 high-res train imgs / all 2,000 official val imgs): predictions upsampled back to
            each val image's NATIVE original resolution, reporting `mIoU_150`, `PixAcc`, and
            `small_region_mIoU` (segments occupying <2% of image area).

Strict Protocol:
  - Never tune hyperparameters or pick checkpoints on test/val sets; ALWAYS evaluate `last.pt` once!
  - Atomic JSON writes after every sub-experiment + Drive mirroring under `v2_step1/dense_baselines/`.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

for p in ("/content", str(Path(__file__).resolve().parent.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_utils import compute_delta_m
from hybrid_student import (
    NativeFPNEdgeNeck,
    NativePyramidMTLModel,
    ProgressiveTaskHead,
    RADIOHybridStudent,
)
from phase0_fast_mtl import GPUNYUv2Bank
from stage2_mtl import NYUv2MetricTracker, depth_loss, normal_loss, seg_loss
from student_radio_v2 import _strip_compile_prefix
from train_stage2 import NYUv2MTLDataset, seed_everything
from v2_code.coco_fast_io import _fast_unzip, fast_download_file, hf_url, resolve_hf_url


CONVNEXT_ARCH = "convnext_tiny.fb_in22k_ft_in1k_384"

# Verified Phase 2 ConvNeXt-Tiny 288x384 results (from v1_runs/phase2_w2_s5a & s5b)
PHASE2_CONVNEXT_288_REF = {
    "v1_4a_hybrid_3t_E3_frozen": {
        "seg_miou": 58.45,
        "depth_absrel": 0.1294,
        "depth_delta1": 0.8459,
        "norm_mean_deg": 20.07,
    },
    "v1_4a_hybrid_3t_E4_joint_bal": {
        "seg_miou": 61.73,
        "depth_absrel": 0.1144,
        "depth_delta1": 0.8777,
        "norm_mean_deg": 19.07,
    },
    "v1_4a_hybrid_5t_E3_frozen": {
        "seg_miou": 59.42,
        "depth_absrel": 0.1256,
        "depth_delta1": 0.8503,
        "norm_mean_deg": 18.89,
    },
    "v1_4a_hybrid_5t_E4_joint_bal": {
        "seg_miou": 62.61,
        "depth_absrel": 0.1150,
        "depth_delta1": 0.8784,
        "norm_mean_deg": 18.21,
    },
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


def _make_lr_lambda(warmup_steps: int, total_steps: int) -> Callable[[int], float]:
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return _fn


def _create_adamw(param_groups: List[Dict[str, Any]]) -> torch.optim.AdamW:
    try:
        return torch.optim.AdamW(param_groups, fused=True)
    except Exception:
        return torch.optim.AdamW(param_groups)


class _PyrWrapper(nn.Module):
    def __init__(self, backbone: RADIOHybridStudent):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        raw = self.backbone.forward_backbone(x, return_pyramid=True, only_pyramid=True)
        return tuple(raw["pyramid"])  # type: ignore[arg-type]


class SingleTaskConvNeXtModel(nn.Module):
    """Exact single-task ConvNeXt-Tiny counterpart to NativePyramidMTLModel."""

    def __init__(
        self,
        task: str,
        arch: str = CONVNEXT_ARCH,
        pretrained: bool = True,
        drop_path_rate: float = 0.05,
        out_channels: Optional[int] = None,
    ):
        super().__init__()
        self.task = task
        self.backbone = RADIOHybridStudent(arch=arch, pretrained=pretrained, drop_path_rate=drop_path_rate)
        mid_dim = 96 if task == "normal" else 128
        if out_channels is None:
            out_channels = {"seg": 13, "depth": 1, "normal": 3}[task]
        self.neck = NativeFPNEdgeNeck(self.backbone.pyramid_dims, mid_dim=mid_dim, use_edge_refine=True)
        self.head = ProgressiveTaskHead(self.neck.out_dim, int(out_channels))

    def decode(self, pyr: List[torch.Tensor], rgb: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        return self.head(self.neck(pyr, rgb), out_hw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pyr = self.backbone.forward_backbone(x, return_pyramid=True, only_pyramid=True)["pyramid"]
        return self.decode(pyr, x, x.shape[-2:])  # type: ignore[arg-type]


def _load_nyuv2_banks(hw: Tuple[int, int], device: str) -> Tuple[GPUNYUv2Bank, GPUNYUv2Bank]:
    from datasets import load_dataset

    print(f"[NYUv2] Loading tanganke/nyuv2 @ {hw[0]}x{hw[1]} -> GPU-resident bank...", flush=True)
    nyu = load_dataset("tanganke/nyuv2")
    test_key = "val" if "val" in nyu else "test"
    train_ds = NYUv2MTLDataset(nyu["train"], is_train=True, out_hw=hw)
    test_ds = NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=hw)
    tr_bank = GPUNYUv2Bank(train_ds.samples, device=device)
    te_bank = GPUNYUv2Bank(test_ds.samples, device=device)
    print(f"[NYUv2] GPU bank ready ({hw[0]}x{hw[1]}): train={tr_bank.n}, test={te_bank.n}", flush=True)
    return tr_bank, te_bank


# ---------------------------------------------------------------------------
# Part 1: E0_init_frozen_convnext & E0_st_convnext (@288x384, exact Phase 2 parity)
# ---------------------------------------------------------------------------

def run_native_mtl_arm(
    arm_name: str,
    stage1_ckpt: Optional[Path],
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    joint: bool,
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_backbone: float = 5e-5,
    seed: int = 42,
    device: str = "cuda",
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Exact Phase 2 ConvNeXt Stage-2 trainer (E0_init_frozen or E3_frozen or E4_joint_bal)."""
    seed_everything(seed)
    t0 = time.time()
    use_pretrained = stage1_ckpt is None
    model = NativePyramidMTLModel(
        arch=CONVNEXT_ARCH, pretrained=use_pretrained, drop_path_rate=0.05
    ).to(device)
    if stage1_ckpt is not None:
        ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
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

    steps_per_ep = max(1, train_bank.n // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, 3 * steps_per_ep)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_lr_lambda(warmup_steps, total_steps))
    amp_dtype = torch.bfloat16
    bb_fn = torch.compile(_PyrWrapper(model.backbone), mode="default")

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
            imgs, t_seg, t_dep, t_nrm = batch["image"], batch["seg"], batch["depth"], batch["normal"]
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
                tot_l.backward()
                torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                opt.step()
            else:
                # 1-backward Shared-Pyramid GradNorm across {seg, depth, normal}
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    pyr = list(bb_fn(imgs))
                pyr_d = [p.detach().requires_grad_(True) for p in pyr]
                fused_gs = [torch.zeros_like(p, dtype=torch.float32) for p in pyr]
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    p_seg, p_dep, p_nrm = model.decode_from_pyramid(pyr_d, imgs, out_hw)
                    l_seg = seg_loss(p_seg, t_seg)
                    l_dep = depth_loss(p_dep, t_dep)
                    l_nrm = normal_loss(p_nrm, t_nrm)

                for lt, retain in ((l_seg, True), (l_dep, True), (l_nrm, False)):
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
                f"  [{arm_name}] ep {ep:02d}/{epochs} "
                f"seg={ep_l['seg']/steps_per_ep:.3f} dep={ep_l['depth']/steps_per_ep:.3f} "
                f"nrm={ep_l['normal']/steps_per_ep:.3f} ({time.time() - t0:.1f}s)",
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
    metrics["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"  >>> [{arm_name}] TEST: {metrics}", flush=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm_name": arm_name,
                "hw": list(train_bank.hw),
                "model_state_dict": _strip_compile_prefix(model.state_dict()),
                "backbone_state_dict": _strip_compile_prefix(model.backbone.state_dict()),
                "metrics": metrics,
            },
            save_path,
        )

    del model, bb_fn, opt, sched
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def run_e0_st_convnext(
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_backbone: float = 5e-5,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Train 3 independent single-task ConvNeXt-Tiny models (Seg / Depth / Normal) @ 288x384."""
    t_all = time.time()
    tracker = NYUv2MetricTracker(num_classes=13)
    per_task_sec: Dict[str, float] = {}
    amp_dtype = torch.bfloat16
    steps_per_ep = max(1, train_bank.n // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, 3 * steps_per_ep)

    for task in ("seg", "depth", "normal"):
        seed_everything(seed)
        t_t = time.time()
        model = SingleTaskConvNeXtModel(task=task, arch=CONVNEXT_ARCH, pretrained=True, drop_path_rate=0.05).to(device)
        bb_params = list(model.backbone.parameters())
        dec_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        opt = _create_adamw([
            {"params": dec_params, "lr": lr_head, "weight_decay": 1e-4},
            {"params": bb_params, "lr": lr_backbone, "weight_decay": 0.05},
        ])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_lr_lambda(warmup_steps, total_steps))
        bb_fn = torch.compile(_PyrWrapper(model.backbone), mode="default")

        for ep in range(1, epochs + 1):
            freeze_bb = ep <= 5
            model.train()
            if freeze_bb:
                model.backbone.eval()
            perm = torch.randperm(train_bank.n, device=device)
            ep_loss = 0.0
            for s in range(steps_per_ep):
                idx = perm[s * batch_size : (s + 1) * batch_size]
                batch = train_bank.sample_batch(idx, augment=True)
                imgs = batch["image"]
                out_hw = imgs.shape[-2:]
                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    if freeze_bb:
                        with torch.no_grad():
                            pyr = list(bb_fn(imgs))
                    else:
                        pyr = list(bb_fn(imgs))
                    pred = model.decode(pyr, imgs, out_hw)
                    if task == "seg":
                        loss = seg_loss(pred, batch["seg"])
                    elif task == "depth":
                        loss = depth_loss(pred, batch["depth"])
                    else:
                        loss = normal_loss(pred, batch["normal"])

                loss.backward()
                torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                if not freeze_bb:
                    torch.nn.utils.clip_grad_norm_(bb_params, 2.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.detach().item())

            if ep in (1, epochs // 2, epochs):
                print(
                    f"  [E0_st_convnext | {task}] ep {ep:02d}/{epochs} "
                    f"loss={ep_loss/steps_per_ep:.4f} ({time.time() - t_t:.1f}s)",
                    flush=True,
                )

        model.eval()
        with torch.no_grad():
            for start in range(0, test_bank.n, batch_size):
                idx = torch.arange(start, min(start + batch_size, test_bank.n), device=device)
                b = test_bank.sample_batch(idx, augment=False)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    pred = model(b["image"])
                if task == "seg":
                    tracker.update_seg(pred, b["seg"])
                elif task == "depth":
                    tracker.update_depth(pred, b["depth"])
                else:
                    tracker.update_normal(pred, b["normal"])

        per_task_sec[task] = round(time.time() - t_t, 1)
        del model, bb_fn, opt, sched
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    metrics = tracker.compute()
    metrics["per_task_sec"] = per_task_sec
    metrics["elapsed_sec"] = round(time.time() - t_all, 1)
    print(f"  >>> [E0_st_convnext (3x independent ConvNeXt-Tiny)] TEST: {metrics}", flush=True)
    return metrics


# ---------------------------------------------------------------------------
# Part 2A: H2 Native 480x640 NYUv2 Depth (`sayakpaul/nyu_depth_v2` Parquet)
# ---------------------------------------------------------------------------

NYU_480_PARQUET_TRAIN = [
    hf_url(f"datasets/sayakpaul/nyu_depth_v2/resolve/refs%2Fconvert%2Fparquet/default/partial-train/{i:04d}.parquet")
    for i in range(8)
]
NYU_480_PARQUET_VAL = [
    hf_url(f"datasets/sayakpaul/nyu_depth_v2/resolve/refs%2Fconvert%2Fparquet/default/partial-validation/{i:04d}.parquet")
    for i in range(2)
]


def _decode_depth_image_to_meters(raw_dep: Any, scale_factor: Optional[float] = None) -> np.ndarray:
    if isinstance(raw_dep, Image.Image):
        arr = np.asarray(raw_dep, dtype=np.float32)
    elif isinstance(raw_dep, dict) and raw_dep.get("bytes") is not None:
        with Image.open(io.BytesIO(raw_dep["bytes"])) as im:
            arr = np.asarray(im, dtype=np.float32)
    else:
        arr = np.asarray(raw_dep, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if scale_factor is None:
        scale_factor = 1000.0 if float(arr.max()) > 100.0 else 1.0
    return arr / scale_factor


class NativeNYUDepthDataset(Dataset):
    """Native 480x640 NYUv2 Depth dataset loaded from HF Parquet."""

    def __init__(
        self,
        hf_split,
        in_hw: Tuple[int, int],
        is_train: bool = True,
        depth_scale: float = 1.0,
    ):
        self.hf_split = hf_split
        self.in_hw = (int(in_hw[0]), int(in_hw[1]))
        self.is_train = bool(is_train)
        self.depth_scale = float(depth_scale)

    def __len__(self) -> int:
        return len(self.hf_split)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.hf_split[idx]
        im = item["image"]
        if isinstance(im, dict) and im.get("bytes") is not None:
            im = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
        else:
            im = im.convert("RGB")
        dep = _decode_depth_image_to_meters(item["depth_map"], scale_factor=self.depth_scale)

        H_in, W_in = self.in_hw
        img_t = torch.from_numpy(np.asarray(im.resize((W_in, H_in), Image.BILINEAR), dtype=np.float32) / 255.0).permute(2, 0, 1)
        dep_t = torch.from_numpy(dep)  # Native 480x640 GT!

        if self.is_train:
            dep_in = F.interpolate(dep_t[None, None], size=(H_in, W_in), mode="nearest")[0, 0]
            if random.random() < 0.5:
                img_t = torch.flip(img_t, dims=[2])
                dep_in = torch.flip(dep_in, dims=[1])
            if random.random() < 0.7:
                sc = random.uniform(0.82, 1.0)
                ch, cw = int(round(H_in * sc)), int(round(W_in * sc))
                top = random.randint(0, H_in - ch)
                left = random.randint(0, W_in - cw)
                img_t = F.interpolate(img_t[:, top : top + ch, left : left + cw].unsqueeze(0), size=(H_in, W_in), mode="bilinear", align_corners=False)[0]
                dep_in = F.interpolate(dep_in[top : top + ch, left : left + cw][None, None], size=(H_in, W_in), mode="nearest")[0, 0] * sc
            if random.random() < 0.5:
                img_t = (img_t * random.uniform(0.88, 1.12)).clamp(0.0, 1.0)
            return img_t, dep_in
        return img_t, dep_t


def _infer_depth_divisor(raw_max: float) -> float:
    if raw_max > 1000.0:
        return 1000.0  # millimeters (uint16)
    if raw_max > 25.0:
        return 25.5    # 8-bit PNG (0..255 mapped to 0..10 m)
    return 1.0         # already in meters


def run_h2_native_nyu_depth_scaling(
    ckpt_5t: Path,
    resolutions: Tuple[Tuple[int, int], ...] = ((288, 384), (384, 512), (480, 640)),
    epochs: int = 12,
    batch_size: int = 16,
    seed: int = 42,
    device: str = "cuda",
    on_run_done: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Evaluate true high-res depth gain on NATIVE 480x640 NYUv2 (sayakpaul/nyu_depth_v2).
    Predictions at every input resolution are upsampled to native 480x640 GT before scoring.
    Strictly reports BOTH Metric (unaligned) and Per-Image Median-Aligned metrics separately!
    """
    from datasets import load_dataset

    t_all = time.time()
    print("\n=== [H2-A] Loading NATIVE 480x640 NYUv2 Depth (sayakpaul/nyu_depth_v2 Parquet) ===", flush=True)
    ds = load_dataset(
        "parquet",
        data_files={
            "train": [resolve_hf_url(u) for u in NYU_480_PARQUET_TRAIN],
            "validation": [resolve_hf_url(u) for u in NYU_480_PARQUET_VAL],
        },
    )
    # Auto-detect native shape and depth unit INDEPENDENTLY for train and validation splits!
    tr0 = ds["train"][0]
    va0 = ds["validation"][0]
    im0 = va0["image"]
    native_hw = (im0.height, im0.width) if isinstance(im0, Image.Image) else tuple(np.asarray(im0).shape[:2])
    tr_max = max(float(np.asarray(ds["train"][i]["depth_map"], dtype=np.float32).max()) for i in range(min(10, len(ds["train"]))))
    va_max = max(float(np.asarray(ds["validation"][i]["depth_map"], dtype=np.float32).max()) for i in range(min(10, len(ds["validation"]))))
    train_depth_scale = _infer_depth_divisor(tr_max)
    val_depth_scale = _infer_depth_divisor(va_max)
    print(
        f"  [H2-A] Native NYU ready: train={len(ds['train'])} (raw_max={tr_max:.2f}, div={train_depth_scale}), "
        f"val={len(ds['validation'])} (raw_max={va_max:.2f}, div={val_depth_scale}), native_hw={native_hw}",
        flush=True,
    )

    ck = torch.load(ckpt_5t, map_location="cpu", weights_only=False)
    results: Dict[str, Any] = {
        "dataset": "sayakpaul/nyu_depth_v2 (Parquet refs/convert/parquet)",
        "native_gt_hw": list(native_hw),
        "n_train": len(ds["train"]),
        "n_val": len(ds["validation"]),
        "train_raw_max": round(tr_max, 2),
        "val_raw_max": round(va_max, 2),
        "train_depth_scale_divisor": train_depth_scale,
        "val_depth_scale_divisor": val_depth_scale,
        "epochs": epochs,
        "eval_protocol": "single-scale, upsampled to native 480x640 GT; Metric (unaligned) and Per-Image Median-Aligned reported SEPARATELY",
        "runs": {},
    }

    amp_dtype = torch.bfloat16
    for mode in ("frozen", "full_ft"):
        for hw in resolutions:
            tag = f"{mode}_{hw[0]}x{hw[1]}"
            seed_everything(seed)
            t_r = time.time()

            tr_ds = NativeNYUDepthDataset(ds["train"], in_hw=hw, is_train=True, depth_scale=train_depth_scale)
            va_ds = NativeNYUDepthDataset(ds["validation"], in_hw=hw, is_train=False, depth_scale=val_depth_scale)
            tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
            va_ld = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

            model = SingleTaskConvNeXtModel(task="depth", arch=CONVNEXT_ARCH, pretrained=False, drop_path_rate=0.05).to(device)
            model.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
            bb_params = list(model.backbone.parameters())
            dec_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]

            if mode == "frozen":
                for p in bb_params:
                    p.requires_grad_(False)
                opt = _create_adamw([{"params": dec_params, "lr": 1e-3, "weight_decay": 1e-4}])
            else:
                opt = _create_adamw([
                    {"params": dec_params, "lr": 1e-3, "weight_decay": 1e-4},
                    {"params": bb_params, "lr": 5e-5, "weight_decay": 0.05},
                ])

            total_steps = epochs * len(tr_ld)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_lr_lambda(max(1, len(tr_ld)), total_steps))

            for ep in range(1, epochs + 1):
                freeze_bb = (mode == "frozen") or (ep <= 2)
                model.train()
                if freeze_bb:
                    model.backbone.eval()
                for imgs, deps in tr_ld:
                    imgs = imgs.to(device, non_blocking=True)
                    deps = deps.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        if freeze_bb:
                            with torch.no_grad():
                                pyr = model.backbone.forward_backbone(imgs, return_pyramid=True, only_pyramid=True)["pyramid"]
                            pred = model.decode(pyr, imgs, hw)  # type: ignore[arg-type]
                        else:
                            pred = model(imgs)
                        loss = depth_loss(pred, deps)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()

            # Eval on NATIVE 480x640 GT (strictly separating Metric vs Per-Image Median-Aligned!)
            model.eval()
            m_absrel = m_rmse = m_d1 = 0.0
            a_absrel = a_rmse = a_d1 = 0.0
            n_imgs = 0
            with torch.no_grad():
                for imgs, deps_gt in va_ld:
                    imgs = imgs.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        pred = F.softplus(model(imgs)).float()  # [B, 1, H_in, W_in]
                    gt_hw = deps_gt.shape[-2:]
                    if pred.shape[-2:] != gt_hw:
                        pred = F.interpolate(pred, size=gt_hw, mode="bilinear", align_corners=False)
                    pred = pred.squeeze(1).cpu()
                    for b in range(pred.shape[0]):
                        t = deps_gt[b].float()
                        # Standard NYUv2 valid depth range (0.01..10.0 m)
                        v = (t > 1e-2) & (t < 10.0)
                        if v.sum() < 100:
                            continue
                        p = pred[b][v].clamp(min=1e-3)
                        tv = t[v]
                        # 1. Metric (unaligned)
                        m_absrel += float(((p - tv).abs() / tv).mean().item())
                        m_rmse += float(torch.sqrt(((p - tv) ** 2).mean()).item())
                        m_d1 += float((torch.maximum(p / tv, tv / p) < 1.25).float().mean().item())
                        # 2. Per-image median-aligned
                        scale_med = float(torch.median(tv) / torch.median(p).clamp(min=1e-6))
                        pa = (p * scale_med).clamp(min=1e-3, max=10.0)
                        a_absrel += float(((pa - tv).abs() / tv).mean().item())
                        a_rmse += float(torch.sqrt(((pa - tv) ** 2).mean()).item())
                        a_d1 += float((torch.maximum(pa / tv, tv / pa) < 1.25).float().mean().item())
                        n_imgs += 1

            n_inv = 1.0 / max(1, n_imgs)
            res_run = {
                "input_hw": list(hw),
                "mode": mode,
                "n_eval_imgs": n_imgs,
                "metric_unaligned": {
                    "absrel": round(m_absrel * n_inv, 4),
                    "rmse": round(m_rmse * n_inv, 4),
                    "delta1": round(m_d1 * n_inv, 4),
                },
                "median_aligned": {
                    "absrel": round(a_absrel * n_inv, 4),
                    "rmse": round(a_rmse * n_inv, 4),
                    "delta1": round(a_d1 * n_inv, 4),
                },
                "elapsed_sec": round(time.time() - t_r, 1),
            }
            results["runs"][tag] = res_run
            print(
                f"  >>> [H2-A NYU480 | {tag}] Metric AbsRel={res_run['metric_unaligned']['absrel']:.4f} "
                f"δ1={res_run['metric_unaligned']['delta1']:.4f} | "
                f"MedAligned AbsRel={res_run['median_aligned']['absrel']:.4f} "
                f"δ1={res_run['median_aligned']['delta1']:.4f} ({res_run['elapsed_sec']}s)",
                flush=True,
            )
            del model, opt, sched
            gc.collect()
            torch.cuda.empty_cache()

    results["total_elapsed_sec"] = round(time.time() - t_all, 1)
    return results


# ---------------------------------------------------------------------------
# Part 2B: H2 Native High-Res ADE20K 150-Class Semantic Segmentation
# ---------------------------------------------------------------------------

class ADE20K150Dataset(Dataset):
    """Official ADEChallengeData2016 150-class semantic segmentation dataset."""

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        in_hw: Tuple[int, int],
        is_train: bool = True,
    ):
        self.pairs = pairs
        self.in_hw = (int(in_hw[0]), int(in_hw[1]))
        self.is_train = bool(is_train)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_p, ann_p = self.pairs[idx]
        H_in, W_in = self.in_hw
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            im_r = im.resize((W_in, H_in), Image.BILINEAR)
            img_t = torch.from_numpy(np.asarray(im_r, dtype=np.float32) / 255.0).permute(2, 0, 1)
        with Image.open(ann_p) as an:
            # ADE20K PNG: 0 = ignore, 1..150 -> map to -1, 0..149
            an_src = an.resize((W_in, H_in), Image.NEAREST) if self.is_train else an
            an_arr = np.asarray(an_src, dtype=np.int64)
            if an_arr.ndim == 3:
                an_arr = an_arr[..., 0]
            seg_t = torch.from_numpy(an_arr) - 1

        if self.is_train:
            if random.random() < 0.5:
                img_t = torch.flip(img_t, dims=[2])
                seg_t = torch.flip(seg_t, dims=[1])
            if random.random() < 0.6:
                sc = random.uniform(0.75, 1.0)
                ch, cw = int(round(H_in * sc)), int(round(W_in * sc))
                top = random.randint(0, H_in - ch)
                left = random.randint(0, W_in - cw)
                img_t = F.interpolate(img_t[:, top : top + ch, left : left + cw].unsqueeze(0), size=(H_in, W_in), mode="bilinear", align_corners=False)[0]
                seg_t = F.interpolate(seg_t[top : top + ch, left : left + cw].float()[None, None], size=(H_in, W_in), mode="nearest")[0, 0].long()
            if random.random() < 0.5:
                img_t = (img_t * random.uniform(0.88, 1.12)).clamp(0.0, 1.0)
        return img_t, seg_t


def _collate_ade_val(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    segs = [b[1] for b in batch]  # variable native shapes!
    return imgs, segs


def run_h2_native_ade20k_scaling(
    ckpt_5t: Path,
    work_root: Path,
    resolutions: Tuple[Tuple[int, int], ...] = ((288, 384), (384, 512), (480, 640)),
    n_train_subset: int = 4000,
    epochs: int = 12,
    batch_size: int = 16,
    seed: int = 42,
    device: str = "cuda",
    only_tags: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    """
    Evaluate true high-res semantic segmentation gain on NATIVE high-res ADE20K (150 classes).
    Predictions at every input resolution are bilinearly upsampled to each validation image's
    NATIVE original (H, W) before computing 150-class mIoU, PixAcc, and small-region (<2% area) mIoU!
    """
    t_all = time.time()
    ade_dir = work_root / "ADEChallengeData2016"
    if not (ade_dir / "images" / "validation").exists():
        z_ade = work_root / "ADEChallengeData2016.zip"
        fast_download_file(
            "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip",
            z_ade,
            num_workers=16,
            min_expected_bytes=900_000_000,
        )
        _fast_unzip(z_ade, work_root)
        z_ade.unlink(missing_ok=True)

    tr_imgs = sorted((ade_dir / "images" / "training").glob("*.jpg"))
    va_imgs = sorted((ade_dir / "images" / "validation").glob("*.jpg"))
    tr_pairs = [(p, ade_dir / "annotations" / "training" / f"{p.stem}.png") for p in tr_imgs]
    va_pairs = [(p, ade_dir / "annotations" / "validation" / f"{p.stem}.png") for p in va_imgs]

    rng = random.Random(seed)
    tr_sub = list(tr_pairs)
    rng.shuffle(tr_sub)
    tr_sub = tr_sub[: min(n_train_subset, len(tr_sub))]

    # Record native val image resolution stats
    val_min_sides: List[int] = []
    for p, _ in va_pairs[:200]:
        with Image.open(p) as im:
            val_min_sides.append(min(im.size))
    med_native_min = float(np.median(val_min_sides)) if val_min_sides else 0.0
    print(
        f"\n=== [H2-B] Native ADE20K-150 ready: train_sub={len(tr_sub)}/{len(tr_pairs)}, "
        f"val={len(va_pairs)}, median_native_min_side={med_native_min:.0f}px ===",
        flush=True,
    )

    ck = torch.load(ckpt_5t, map_location="cpu", weights_only=False)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    results: Dict[str, Any] = {
        "dataset": "ADEChallengeData2016 (150-class semantic seg)",
        "n_train": len(tr_sub),
        "n_val": len(va_pairs),
        "val_sample200_median_native_min_side_px": round(med_native_min, 1),
        "epochs": epochs,
        "eval_protocol": "single-scale, logits upsampled to each val image's NATIVE original resolution; includes small-region (<2% image area) mIoU",
        "runs": {},
    }

    amp_dtype = torch.bfloat16
    num_classes = 150
    for mode in ("frozen", "full_ft"):
        for hw in resolutions:
            tag = f"{mode}_{hw[0]}x{hw[1]}"
            if only_tags is not None and tag not in only_tags:
                continue
            seed_everything(seed)
            t_r = time.time()

            # Use exact-equivalent gradient accumulation when full_ft @ >=480x640 on <=30GB GPUs (e.g. L4 22GB)
            grad_accum = 2 if (mode == "full_ft" and hw[0] * hw[1] >= 480 * 640 and vram_gb < 30.0 and batch_size >= 16) else 1
            micro_bs = batch_size // grad_accum
            eval_bs = min(batch_size, 8) if (hw[0] * hw[1] >= 480 * 640 and vram_gb < 30.0) else batch_size

            tr_ds = ADE20K150Dataset(tr_sub, in_hw=hw, is_train=True)
            va_ds = ADE20K150Dataset(va_pairs, in_hw=hw, is_train=False)
            tr_ld = DataLoader(tr_ds, batch_size=micro_bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
            va_ld = DataLoader(va_ds, batch_size=eval_bs, shuffle=False, num_workers=4, pin_memory=True, collate_fn=_collate_ade_val)

            model = SingleTaskConvNeXtModel(
                task="seg", arch=CONVNEXT_ARCH, pretrained=False, drop_path_rate=0.05, out_channels=num_classes
            ).to(device)
            model.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
            bb_params = list(model.backbone.parameters())
            dec_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]

            if mode == "frozen":
                for p in bb_params:
                    p.requires_grad_(False)
                opt = _create_adamw([{"params": dec_params, "lr": 1e-3, "weight_decay": 1e-4}])
            else:
                opt = _create_adamw([
                    {"params": dec_params, "lr": 1e-3, "weight_decay": 1e-4},
                    {"params": bb_params, "lr": 5e-5, "weight_decay": 0.05},
                ])

            steps_per_ep = max(1, len(tr_ld) // grad_accum)
            total_steps = epochs * steps_per_ep
            sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_lr_lambda(max(1, steps_per_ep), total_steps))
            if grad_accum > 1:
                print(
                    f"  [H2-B {tag}] Using micro_bs={micro_bs} x grad_accum={grad_accum} (eff_bs={batch_size}, steps/ep={steps_per_ep}) on {vram_gb:.1f}GB GPU",
                    flush=True,
                )

            for ep in range(1, epochs + 1):
                freeze_bb = (mode == "frozen") or (ep <= 2)
                model.train()
                if freeze_bb:
                    model.backbone.eval()
                opt.zero_grad(set_to_none=True)
                for step_i, (imgs, segs) in enumerate(tr_ld, start=1):
                    imgs = imgs.to(device, non_blocking=True)
                    segs = segs.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        if freeze_bb:
                            with torch.no_grad():
                                pyr = model.backbone.forward_backbone(imgs, return_pyramid=True, only_pyramid=True)["pyramid"]
                            logits = model.decode(pyr, imgs, hw)  # type: ignore[arg-type]
                        else:
                            logits = model(imgs)
                        loss = F.cross_entropy(logits, segs, ignore_index=-1) / grad_accum
                    loss.backward()
                    if step_i % grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)

            # Eval on NATIVE validation resolution
            model.eval()
            conf_all = torch.zeros((num_classes, num_classes), dtype=torch.int64)
            small_tp = torch.zeros(num_classes, dtype=torch.int64)
            small_gt = torch.zeros(num_classes, dtype=torch.int64)
            small_pred_on_small_or_fp = torch.zeros(num_classes, dtype=torch.int64)

            with torch.no_grad():
                for imgs, seg_list in va_ld:
                    imgs = imgs.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(imgs)  # [B, 150, H_in, W_in]
                    for b, tgt in enumerate(seg_list):
                        gt_hw = tgt.shape[-2:]
                        lg = F.interpolate(logits[b : b + 1].float(), size=gt_hw, mode="bilinear", align_corners=False)[0]
                        pred = lg.argmax(dim=0).cpu()
                        valid = (tgt >= 0) & (tgt < num_classes)
                        if not valid.any():
                            continue
                        p_v = pred[valid]
                        t_v = tgt[valid]
                        idx_cm = t_v * num_classes + p_v
                        conf_all += torch.bincount(idx_cm, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

                        # Small-region recall & precision proxy: GT classes covering <2% of image area
                        n_tot_pix = int(gt_hw[0] * gt_hw[1])
                        gt_counts = torch.bincount(t_v, minlength=num_classes)
                        small_cls = (gt_counts > 0) & (gt_counts < max(1, int(0.02 * n_tot_pix)))
                        if small_cls.any():
                            small_mask = small_cls[t_v]
                            st = t_v[small_mask]
                            sp = p_v[small_mask]
                            small_gt += torch.bincount(st, minlength=num_classes)
                            hit = sp == st
                            if hit.any():
                                small_tp += torch.bincount(st[hit], minlength=num_classes)
                            small_pred_on_small_or_fp += torch.bincount(sp, minlength=num_classes)

            diag = conf_all.diag().float()
            union = (conf_all.sum(1) + conf_all.sum(0) - conf_all.diag()).float()
            present = conf_all.sum(1) > 0
            miou = float((diag[present] / union[present].clamp(min=1.0)).mean().item() * 100.0)
            pix_acc = float(diag.sum().item() / max(1.0, conf_all.sum().float().item()) * 100.0)
            # Small-region pixel recall (mAcc over <2% area segments)
            sm_present = small_gt > 0
            small_pix_recall = float((small_tp[sm_present].float() / small_gt[sm_present].float()).mean().item() * 100.0) if sm_present.any() else 0.0

            res_run = {
                "input_hw": list(hw),
                "mode": mode,
                "miou_150": round(miou, 2),
                "pix_acc": round(pix_acc, 2),
                "small_region_lt2pct_class_recall": round(small_pix_recall, 2),
                "elapsed_sec": round(time.time() - t_r, 1),
            }
            results["runs"][tag] = res_run
            print(
                f"  >>> [H2-B ADE20K-150 | {tag}] mIoU={res_run['miou_150']:.2f} "
                f"PixAcc={res_run['pix_acc']:.2f} Small(<2%)Recall={res_run['small_region_lt2pct_class_recall']:.2f} "
                f"({res_run['elapsed_sec']}s)",
                flush=True,
            )
            del model, opt, sched
            gc.collect()
            torch.cuda.empty_cache()

    results["total_elapsed_sec"] = round(time.time() - t_all, 1)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Step 1 Batch 1A: Dense Baselines & H2 Native High-Res Scaling")
    parser.add_argument("--out-dir", type=str, default="/content/v2_s1a_dense_out")
    parser.add_argument("--work-dir", type=str, default="", help="Scratch dir for ADE20K download (default: <out-dir>/h2_ade20k)")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/multi_teacher_distill")
    parser.add_argument("--ckpt-5t", type=str, default="")
    parser.add_argument("--only-h2b-tags", type=str, default="")
    parser.add_argument("--epochs-nyu", type=int, default=60)
    parser.add_argument("--epochs-h2", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-h2", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    h2_work_root = Path(args.work_dir).expanduser() if args.work_dir else (out_dir / "h2_ade20k")
    drive_root = Path(args.drive_root).expanduser()
    drive_out = drive_root / "v2_step1" / "dense_baselines" if drive_root.exists() else None
    summary_path = out_dir / "step1_dense_baselines_summary.json"
    device = "cuda"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    ckpt_5t = Path(args.ckpt_5t).expanduser() if args.ckpt_5t else (drive_root / "phase2_ckpts" / "v1_4a_hybrid_5t" / "student_last.pt")
    assert ckpt_5t.exists(), f"Missing Phase 2 5T checkpoint: {ckpt_5t}"

    if args.only_h2b_tags:
        tags = tuple(t.strip() for t in args.only_h2b_tags.split(",") if t.strip())
        res_h2b = run_h2_native_ade20k_scaling(
            ckpt_5t=ckpt_5t,
            work_root=h2_work_root,
            epochs=args.epochs_h2,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            only_tags=tags,
        )
        out_p = out_dir / "h2b_ade20k_patch_summary.json"
        _atomic_write_json(out_p, {
            "gpu": torch.cuda.get_device_name(0),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
            "seed": args.seed,
            "only_tags": list(tags),
            "h2_native_ade20k_150_seg": res_h2b,
        })
        print(f"\n=== H2-B ADE20K Patch COMPLETE -> {out_p} ===", flush=True)
        return

    master: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "arch": CONVNEXT_ARCH,
        "ckpt_5t": str(ckpt_5t),
        "seed": args.seed,
    }
    # Resume from existing Drive/local summary so completed blocks are never recomputed!
    for cand in (summary_path, (drive_out / "step1_dense_baselines_summary.json") if drive_out is not None else None):
        if cand is not None and cand.exists():
            try:
                prev = json.loads(cand.read_text(encoding="utf-8"))
                master.update(prev)
                master["gpu"] = torch.cuda.get_device_name(0)
                print(f"[Resume] Loaded existing dense summary from {cand} (keys={list(master.keys())})", flush=True)
                break
            except Exception as exc:
                print(f"[Warn] Could not parse existing summary {cand}: {exc}", flush=True)

    # 1. Same-architecture ConvNeXt-Tiny baselines @ 288x384 (exact Phase 2 parity)
    need_288 = ("E0_init_frozen_convnext_288x384" not in master) or ("E0_st_convnext_288x384" not in master)
    if need_288:
        tr_288, te_288 = _load_nyuv2_banks((288, 384), device=device)

        if "E0_init_frozen_convnext_288x384" not in master:
            print("\n=== [1/4] E0_init_frozen_convnext @ 288x384 (60 ep) ===", flush=True)
            e0_init_m = run_native_mtl_arm(
                arm_name="E0_init_frozen_convnext",
                stage1_ckpt=None,
                train_bank=tr_288,
                test_bank=te_288,
                joint=False,
                epochs=args.epochs_nyu,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
                save_path=out_dir / "E0_init_frozen_convnext_last.pt",
            )
            master["E0_init_frozen_convnext_288x384"] = e0_init_m
            _atomic_write_json(summary_path, master)
            _mirror_to_drive(summary_path, drive_out)

        if "E0_st_convnext_288x384" not in master:
            print("\n=== [2/4] E0_st_convnext (3x independent ConvNeXt-Tiny) @ 288x384 (60 ep) ===", flush=True)
            e0_st_m = run_e0_st_convnext(
                train_bank=tr_288,
                test_bank=te_288,
                epochs=args.epochs_nyu,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
            )
            master["E0_st_convnext_288x384"] = e0_st_m

            same_arch_dm: Dict[str, Any] = {}
            for k, ref_m in PHASE2_CONVNEXT_288_REF.items():
                same_arch_dm[k] = {
                    "vs_E0_st_convnext": compute_delta_m(ref_m, e0_st_m),
                    "vs_E0_init_frozen_convnext": compute_delta_m(ref_m, master["E0_init_frozen_convnext_288x384"]),
                }
            master["same_arch_convnext_delta_m_288x384"] = same_arch_dm
            print("\n  [Same-Arch ConvNeXt-Tiny Delta-m @ 288x384]:", flush=True)
            print(json.dumps(same_arch_dm, indent=2), flush=True)
            _atomic_write_json(summary_path, master)
            _mirror_to_drive(summary_path, drive_out)

        del tr_288, te_288
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[Resume] Skipping [1/4] E0_init_frozen_convnext & [2/4] E0_st_convnext (already in Drive summary).", flush=True)

    e0_st_m = master["E0_st_convnext_288x384"]

    # 2. v1_4a_hybrid_5t on tanganke/nyuv2 @ 384x512 (exact reference ceiling for Step 1 D3_joint_shared)
    if "nyuv2_384x512_upsampled_5t" not in master:
        print("\n=== [3/4] v1_4a_hybrid_5t on tanganke/nyuv2 @ 384x512 (upsampled from 288x384) ===", flush=True)
        tr_384, te_384 = _load_nyuv2_banks((384, 512), device=device)
        e3_384 = run_native_mtl_arm(
            arm_name="v1_4a_hybrid_5t_E3_frozen_384x512",
            stage1_ckpt=ckpt_5t,
            train_bank=tr_384,
            test_bank=te_384,
            joint=False,
            epochs=args.epochs_nyu,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            save_path=out_dir / "v1_4a_hybrid_5t_E3_frozen_384x512_last.pt",
        )
        e4_384 = run_native_mtl_arm(
            arm_name="v1_4a_hybrid_5t_E4_joint_bal_384x512",
            stage1_ckpt=ckpt_5t,
            train_bank=tr_384,
            test_bank=te_384,
            joint=True,
            epochs=args.epochs_nyu,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            save_path=out_dir / "v1_4a_hybrid_5t_E4_joint_bal_384x512_last.pt",
        )
        master["nyuv2_384x512_upsampled_5t"] = {
            "upsampled_from_native_288x384": True,
            "E3_frozen": e3_384,
            "E4_joint_bal": e4_384,
            "delta_m_vs_E0_st_convnext_288_cross_res": {
                "E3_frozen": compute_delta_m(e3_384, e0_st_m),
                "E4_joint_bal": compute_delta_m(e4_384, e0_st_m),
            },
        }
        _atomic_write_json(summary_path, master)
        _mirror_to_drive(summary_path, drive_out)
        _mirror_to_drive(out_dir / "v1_4a_hybrid_5t_E3_frozen_384x512_last.pt", drive_out)
        _mirror_to_drive(out_dir / "v1_4a_hybrid_5t_E4_joint_bal_384x512_last.pt", drive_out)

        del tr_384, te_384
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[Resume] Skipping [3/4] nyuv2_384x512_upsampled_5t (already in Drive summary).", flush=True)

    # 3. H2 Native High-Resolution Real-Dataset Scaling (480x640 NYUv2 Depth + ADE20K-150 Seg)
    if not args.skip_h2:
        prev_nyu = master.get("h2_native_480x640_nyu_depth", {})
        nyu_done = (
            isinstance(prev_nyu, dict)
            and "error" not in prev_nyu
            and len(prev_nyu.get("runs", {})) == 6
            and "train_depth_scale_divisor" in prev_nyu
        )
        if not nyu_done:
            try:
                master["h2_native_480x640_nyu_depth"] = run_h2_native_nyu_depth_scaling(
                    ckpt_5t=ckpt_5t,
                    epochs=args.epochs_h2,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    device=device,
                )
            except Exception as exc:
                print(f"  [ERROR] H2-A Native NYU Depth failed: {exc}", flush=True)
                master["h2_native_480x640_nyu_depth"] = {"error": str(exc)}
            _atomic_write_json(summary_path, master)
            _mirror_to_drive(summary_path, drive_out)
        else:
            print("[Resume] Skipping H2-A Native NYU480 Depth (already complete with calibrated scales).", flush=True)

        prev_ade = master.get("h2_native_ade20k_150_seg", {})
        ade_done = isinstance(prev_ade, dict) and "error" not in prev_ade and len(prev_ade.get("runs", {})) == 6
        if not ade_done:
            try:
                master["h2_native_ade20k_150_seg"] = run_h2_native_ade20k_scaling(
                    ckpt_5t=ckpt_5t,
                    work_root=h2_work_root,
                    epochs=args.epochs_h2,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    device=device,
                )
            except Exception as exc:
                print(f"  [ERROR] H2-B Native ADE20K-150 failed: {exc}", flush=True)
                master["h2_native_ade20k_150_seg"] = {"error": str(exc)}
            _atomic_write_json(summary_path, master)
            _mirror_to_drive(summary_path, drive_out)
        else:
            print("[Resume] Skipping H2-B Native ADE20K-150 Seg (already complete).", flush=True)

    master["total_elapsed_sec"] = round(time.time() - t_start, 1)
    _atomic_write_json(summary_path, master)
    _mirror_to_drive(summary_path, drive_out)
    print(f"\n=== Step 1 Dense Baselines & H2 Native Scaling COMPLETE ({master['total_elapsed_sec']}s) -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
