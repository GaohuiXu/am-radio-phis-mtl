"""
Stage 2 NYUv2-MTL Multi-Task Trainer & Evaluator for Arms E0-init, E0-st, E1, E2, E3, E4.

Strict Protocol (no test leakage!):
  - Dataset: tanganke/nyuv2 (standard MTAN/LibMTL split: 795 train / 654 test, 288x384).
  - Never tune hyperparameters or cherry-pick checkpoints on the 654-image test split!
  - Fixed cosine schedule, evaluate final checkpoint (last.pt) on test split once.
  - Reports exact single-scale (NO TTA) metrics for all 3 dense tasks:
      * 13-class Semantic Seg : mIoU (↑), Pixel Acc (↑)
      * Monocular Metric Depth: AbsRel (↓), delta1 (↑), RMSE (↓)
      * 3D Surface Normals    : Mean Angle Err deg (↓), % < 11.25 deg (↑)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from stage2_mtl import (
    LiteDPTHead,
    NYUv2MetricTracker,
    depth_loss,
    inject_lora_into_vit,
    normal_loss,
    seg_loss,
)
from student_radio import RADIOViTSmall


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NYUv2MTLDataset(Dataset):
    """
    Wraps HuggingFace tanganke/nyuv2 into aligned [3, H, W] float32 RGB in [0, 1],
    [H, W] int64 seg (-1 ignore, 0..12 classes), [H, W] float32 metric depth,
    and [3, H, W] float32 unit surface normals.
    """

    def __init__(self, hf_split, is_train: bool = True, out_hw: Tuple[int, int] = (288, 384)):
        self.is_train = is_train
        self.out_hw = out_hw
        self.cols = set(hf_split.column_names)
        hf_t = hf_split.with_format("torch")
        # Pre-cache in RAM (~795 or 654 small tensors -> super fast training!)
        self.samples = [self._parse_item(hf_t[i]) for i in range(len(hf_t))]

    def _to_rgb_tensor(self, raw) -> torch.Tensor:
        if isinstance(raw, Image.Image):
            arr = np.asarray(raw.convert("RGB"), dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)
        else:
            t = torch.as_tensor(raw, dtype=torch.float32)
            if t.ndim == 3 and t.shape[-1] == 3:
                t = t.permute(2, 0, 1)
            if t.max() > 1.5:
                t = t / 255.0
        return t.clamp(0.0, 1.0)

    def _parse_item(self, item: Dict) -> Dict[str, torch.Tensor]:
        img = self._to_rgb_tensor(item["image"])

        # Segmentation label
        seg_key = "segmentation" if "segmentation" in self.cols else "label"
        seg = torch.as_tensor(item[seg_key])
        if seg.ndim == 3:
            seg = seg.squeeze()
        seg = seg.long()
        # Standard MTAN/LibMTL NYUv2 uses -1 for ignore (or 255 -> map to -1)
        seg = torch.where(seg >= 13, torch.tensor(-1, dtype=torch.long), seg)

        # Depth
        dep = torch.as_tensor(item["depth"], dtype=torch.float32)
        if dep.ndim == 3:
            dep = dep.squeeze()

        # Normals [3, H, W]
        norm_key = "normal" if "normal" in self.cols else "normals"
        nrm = torch.as_tensor(item[norm_key], dtype=torch.float32)
        if nrm.ndim == 3 and nrm.shape[-1] == 3 and nrm.shape[0] != 3:
            nrm = nrm.permute(2, 0, 1)

        # Ensure exact multiples of 16 (288x384 already is: 18x24 patches!)
        H, W = self.out_hw
        if img.shape[-2:] != (H, W):
            img = F.interpolate(img.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0]
            seg = F.interpolate(seg.float()[None, None], size=(H, W), mode="nearest")[0, 0].long()
            dep = F.interpolate(dep[None, None], size=(H, W), mode="nearest")[0, 0]
            nrm = F.interpolate(nrm.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0]

        return {"image": img, "seg": seg, "depth": dep, "normal": nrm}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        img = s["image"].clone()
        seg = s["seg"].clone()
        dep = s["depth"].clone()
        nrm = s["normal"].clone()

        if self.is_train:
            # Synchronized random horizontal flip (flip x-component of surface normals!)
            if random.random() < 0.5:
                img = torch.flip(img, dims=[2])
                seg = torch.flip(seg, dims=[1])
                dep = torch.flip(dep, dims=[1])
                nrm = torch.flip(nrm, dims=[2])
                nrm[0] = -nrm[0]

            # Synchronized mild random scale crop (0.85..1.0) preserving metric depth!
            if random.random() < 0.7:
                scale = random.uniform(0.82, 1.0)
                H, W = self.out_hw
                ch = int(round(H * scale))
                cw = int(round(W * scale))
                top = random.randint(0, H - ch)
                left = random.randint(0, W - cw)
                img = F.interpolate(img[:, top:top+ch, left:left+cw].unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0]
                seg = F.interpolate(seg[top:top+ch, left:left+cw].float()[None, None], size=(H, W), mode="nearest")[0, 0].long()
                dep = F.interpolate(dep[top:top+ch, left:left+cw][None, None], size=(H, W), mode="nearest")[0, 0] * scale
                nrm = F.interpolate(nrm[:, top:top+ch, left:left+cw].unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0]

            # Mild photometric jitter on RGB only
            if random.random() < 0.5:
                bright = random.uniform(0.88, 1.12)
                img = (img * bright).clamp(0.0, 1.0)

        return {"image": img, "seg": seg, "depth": dep, "normal": nrm}


def load_student_backbone(stage1_ckpt: Optional[str], device: str) -> RADIOViTSmall:
    student = RADIOViTSmall(pretrained=True, drop_path_rate=0.05)
    if stage1_ckpt is not None:
        ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = student.load_state_dict(ckpt["backbone_state_dict"], strict=True)
        print(f"[Stage2] Loaded Stage-1 backbone from {stage1_ckpt} (ep={ckpt.get('epoch')})", flush=True)
    else:
        print("[Stage2] Using raw un-distilled ImageNet-1k vit_small_patch16_224 backbone", flush=True)
    return student.to(device)


def train_single_task_head(
    task: str,
    stage1_ckpt: Optional[str],
    train_dl: DataLoader,
    test_dl: DataLoader,
    mode: str,
    epochs: int,
    lr_head: float,
    lr_backbone: float,
    lora_rank: int,
    device: str,
    out_dir: Path,
) -> Dict[str, float]:
    """
    Train one task ('seg', 'depth', 'normal') under:
      - 'frozen'      : backbone 100% frozen (0 cross-task conflict!)
      - 'frozen_lora' : backbone frozen + task-specific LoRA on blocks 8..11
      - 'full_ft'     : full single-task finetuning (E0-st upper bound)
    """
    out_ch = {"seg": 13, "depth": 1, "normal": 3}[task]
    student = load_student_backbone(stage1_ckpt, device)
    head = LiteDPTHead(in_dim=384, mid_dim=128, out_channels=out_ch).to(device)

    param_groups = [{"params": head.parameters(), "lr": lr_head, "weight_decay": 1e-4}]
    if mode == "frozen":
        for p in student.parameters():
            p.requires_grad_(False)
        student.eval()
    elif mode == "frozen_lora":
        n_lora = inject_lora_into_vit(student, blocks=(8, 9, 10, 11), rank=lora_rank)
        lora_params = [p for p in student.parameters() if p.requires_grad]
        param_groups.append({"params": lora_params, "lr": lr_head * 0.5, "weight_decay": 1e-4})
        print(f"  [{task}] Injected LoRA (rank={lora_rank}): {n_lora/1e3:.1f}K trainable backbone params", flush=True)
    elif mode == "full_ft":
        param_groups.append({"params": student.parameters(), "lr": lr_backbone, "weight_decay": 0.05})
    else:
        raise ValueError(mode)

    optimizer = torch.optim.AdamW(param_groups)
    total_steps = epochs * len(train_dl)
    warmup_steps = max(1, 3 * len(train_dl))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    t0 = time.time()
    for ep in range(1, epochs + 1):
        head.train()
        if mode == "frozen":
            student.eval()
        else:
            student.train()
        ep_loss = 0.0

        for batch in train_dl:
            imgs = batch["image"].to(device, non_blocking=True)
            tgt = batch[task].to(device, non_blocking=True)
            out_hw = imgs.shape[-2:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                if mode == "frozen":
                    with torch.no_grad():
                        pyr = student.forward_backbone(imgs, return_pyramid=True)["pyramid"]
                else:
                    pyr = student.forward_backbone(imgs, return_pyramid=True)["pyramid"]
                pred = head(pyr, out_hw)
                if task == "seg":
                    loss = seg_loss(pred, tgt)
                elif task == "depth":
                    loss = depth_loss(pred, tgt)
                else:
                    loss = normal_loss(pred, tgt)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(head.parameters()) + [p for p in student.parameters() if p.requires_grad], 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(head.parameters()) + [p for p in student.parameters() if p.requires_grad], 2.0)
                optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())

        if ep in (1, epochs // 2, epochs):
            print(f"  [{task:6s} | {mode}] ep {ep:02d}/{epochs} loss={ep_loss/len(train_dl):.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Final evaluation on test set (last.pt strictly!)
    student.eval()
    head.eval()
    tracker = NYUv2MetricTracker(num_classes=13)
    with torch.no_grad():
        for batch in test_dl:
            imgs = batch["image"].to(device, non_blocking=True)
            tgt = batch[task].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                pyr = student.forward_backbone(imgs, return_pyramid=True)["pyramid"]
                pred = head(pyr, imgs.shape[-2:])
            if task == "seg":
                tracker.update_seg(pred, tgt)
            elif task == "depth":
                tracker.update_depth(pred, tgt)
            else:
                tracker.update_normal(pred, tgt)

    metrics = tracker.compute()
    print(f"  >>> [{task:6s} | {mode}] TEST: {metrics}", flush=True)

    # Save head (and LoRA weights if applicable)
    save_obj = {"task": task, "mode": mode, "head_state_dict": head.state_dict(), "metrics": metrics}
    if mode == "frozen_lora":
        save_obj["lora_state_dict"] = {k: v.cpu() for k, v in student.state_dict().items() if "lora_" in k}
    torch.save(save_obj, out_dir / f"{task}_last.pt")
    return metrics


def train_joint_mtl(
    stage1_ckpt: Optional[str],
    train_dl: DataLoader,
    test_dl: DataLoader,
    balanced: bool,
    epochs: int,
    lr_head: float,
    lr_backbone: float,
    device: str,
    out_dir: Path,
) -> Dict[str, float]:
    """
    Jointly train 1 shared ViT-Small + 3 heads on NYUv2-MTL:
      - balanced=False (E1): naive equal sum of 3 task losses (classic MTL conflict baseline)
      - balanced=True  (E4-joint): 5-epoch head warmup + low backbone lr + per-task grad normalization
    """
    student = load_student_backbone(stage1_ckpt, device)
    heads = nn.ModuleDict({
        "seg": LiteDPTHead(384, 128, 13),
        "depth": LiteDPTHead(384, 128, 1),
        "normal": LiteDPTHead(384, 128, 3),
    }).to(device)

    optimizer = torch.optim.AdamW([
        {"params": heads.parameters(), "lr": lr_head, "weight_decay": 1e-4},
        {"params": student.parameters(), "lr": lr_backbone, "weight_decay": 0.05},
    ])
    total_steps = epochs * len(train_dl)
    warmup_steps = max(1, 3 * len(train_dl))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    shared_params = [p for p in student.parameters() if p.requires_grad]
    t0 = time.time()
    grad_log = []

    for ep in range(1, epochs + 1):
        heads.train()
        freeze_bb = balanced and (ep <= 5)
        if freeze_bb:
            student.eval()
        else:
            student.train()
        ep_losses = {"seg": 0.0, "depth": 0.0, "normal": 0.0}

        for step, batch in enumerate(train_dl):
            imgs = batch["image"].to(device, non_blocking=True)
            t_seg = batch["seg"].to(device, non_blocking=True)
            t_dep = batch["depth"].to(device, non_blocking=True)
            t_nrm = batch["normal"].to(device, non_blocking=True)
            out_hw = imgs.shape[-2:]

            optimizer.zero_grad(set_to_none=True)
            use_amp = not (balanced and amp_dtype == torch.float16)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                if freeze_bb:
                    with torch.no_grad():
                        pyr = student.forward_backbone(imgs, return_pyramid=True)["pyramid"]
                else:
                    pyr = student.forward_backbone(imgs, return_pyramid=True)["pyramid"]

                l_seg = seg_loss(heads["seg"](pyr, out_hw), t_seg)
                l_dep = depth_loss(heads["depth"](pyr, out_hw), t_dep)
                l_nrm = normal_loss(heads["normal"](pyr, out_hw), t_nrm)

            if balanced and not freeze_bb:
                # Per-task independent gradient normalization on shared backbone
                # (heads receive their own unscaled gradients; backbone receives unit-norm avg!)
                losses = {"seg": l_seg, "depth": l_dep, "normal": l_nrm}
                bb_grads_acc = [torch.zeros_like(p) for p in shared_params]
                for t_name, l_t in losses.items():
                    h_params = list(heads[t_name].parameters())
                    gs = torch.autograd.grad(l_t, h_params + shared_params, retain_graph=(t_name != "normal"))
                    for hp, g in zip(h_params, gs[:len(h_params)]):
                        hp.grad = g
                    bb_gs = gs[len(h_params):]
                    gnorm = torch.sqrt(sum((g.float() ** 2).sum() for g in bb_gs) + 1e-12)
                    for acc, g in zip(bb_grads_acc, bb_gs):
                        acc.add_(g / (gnorm + 1e-6), alpha=1.0 / 3.0)
                for p, acc in zip(shared_params, bb_grads_acc):
                    p.grad = acc
                torch.nn.utils.clip_grad_norm_(heads.parameters(), 2.0)
                optimizer.step()
            else:
                total_l = l_seg + l_dep + l_nrm
                if scaler.is_enabled():
                    scaler.scale(total_l).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(list(heads.parameters()) + shared_params, 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_l.backward()
                    torch.nn.utils.clip_grad_norm_(list(heads.parameters()) + shared_params, 2.0)
                    optimizer.step()

            scheduler.step()
            ep_losses["seg"] += float(l_seg.item())
            ep_losses["depth"] += float(l_dep.item())
            ep_losses["normal"] += float(l_nrm.item())

        if ep in (1, epochs // 2, epochs):
            n = len(train_dl)
            print(
                f"  [joint bal={balanced}] ep {ep:02d}/{epochs} "
                f"seg={ep_losses['seg']/n:.3f} dep={ep_losses['depth']/n:.3f} nrm={ep_losses['normal']/n:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    student.eval()
    heads.eval()
    tracker = NYUv2MetricTracker(num_classes=13)
    with torch.no_grad():
        for batch in test_dl:
            imgs = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                pyr = student.forward_backbone(imgs, return_pyramid=True)["pyramid"]
                tracker.update_seg(heads["seg"](pyr, imgs.shape[-2:]), batch["seg"])
                tracker.update_depth(heads["depth"](pyr, imgs.shape[-2:]), batch["depth"])
                tracker.update_normal(heads["normal"](pyr, imgs.shape[-2:]), batch["normal"])

    metrics = tracker.compute()
    print(f"  >>> [joint bal={balanced}] TEST: {metrics}", flush=True)
    torch.save(
        {"backbone_state_dict": student.state_dict(), "heads_state_dict": heads.state_dict(), "metrics": metrics},
        out_dir / "joint_last.pt",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=str, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["frozen", "frozen_lora", "full_ft", "joint_naive", "joint_bal"],
    )
    parser.add_argument("--stage1-ckpt", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="/content/outputs_stage2")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    out_dir = Path(args.out_dir) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    nyu = load_dataset("tanganke/nyuv2")
    test_split_key = "val" if "val" in nyu else "test"
    train_ds = NYUv2MTLDataset(nyu["train"], is_train=True)
    test_ds = NYUv2MTLDataset(nyu[test_split_key], is_train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print(f"=== Stage 2 Arm: {args.arm} | mode={args.mode} | train={len(train_ds)} test={len(test_ds)} ===", flush=True)

    all_metrics: Dict[str, float] = {}
    if args.mode in ("frozen", "frozen_lora", "full_ft"):
        for task in ("seg", "depth", "normal"):
            seed_everything(args.seed)
            m = train_single_task_head(
                task=task,
                stage1_ckpt=args.stage1_ckpt,
                train_dl=train_dl,
                test_dl=test_dl,
                mode=args.mode,
                epochs=args.epochs,
                lr_head=args.lr_head,
                lr_backbone=args.lr_backbone,
                lora_rank=args.lora_rank,
                device=device,
                out_dir=out_dir,
            )
            all_metrics.update(m)
    else:
        all_metrics = train_joint_mtl(
            stage1_ckpt=args.stage1_ckpt,
            train_dl=train_dl,
            test_dl=test_dl,
            balanced=(args.mode == "joint_bal"),
            epochs=args.epochs,
            lr_head=args.lr_head,
            lr_backbone=args.lr_backbone,
            device=device,
            out_dir=out_dir,
        )

    summary = {"arm": args.arm, "args": vars(args), "test_metrics": all_metrics}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== FINISHED {args.arm}: {json.dumps(all_metrics, indent=2)} ===", flush=True)


if __name__ == "__main__":
    main()
