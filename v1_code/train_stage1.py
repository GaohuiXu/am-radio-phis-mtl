"""
Stage 1 Multi-Teacher Representation Agglomeration Trainer (AM-RADIO + PHI-S + RADIOv2.5).

Trains a single ~22M ViT-Small backbone from 3 frozen heterogeneous giant teachers (~1.04B):
  - T1: google/siglip-so400m-patch14-384  (400M, semantic & open-vocab)
  - T2: facebook/dinov2-large             (304M, dense self-supervised structure)
  - T3: depth-anything/Depth-Anything-V2-Large-hf (335M, 3D monocular geometry DPT neck)

Cleanly supports the two core Stage-1 ablation arms:
  - E2 (--loss-mode raw_mse)  : Per-Teacher Adaptors, NO PHI-S, raw MSE (proves variance dominance)
  - E3 (--loss-mode phis_dual): Exact PHI-S + Cosine/Smooth-L1 + Multi-Resolution [256, 320, 384]

Logs every epoch:
  - Per-teacher feature cosine fidelity & R^2
  - Exact per-teacher backbone gradient norms, max/min ratio, and pairwise gradient cosines
  - Zero-Shot Open-Vocabulary classification Top-1 Acc (via SigLIP Text Encoder, 0 extra training!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from phis import PHISParams, RunningFeatureStats, fit_phis_from_stats, verify_phis_exactness
from student_radio import (
    RADIOStage1Model,
    compute_stage1_losses,
    measure_teacher_backbone_grads,
)
from teachers import HeterogeneousTeacherSuite


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ImageFolderListDataset(Dataset):
    """Fast local SSD image dataset returning [3, H, W] float32 in [0, 1]."""

    def __init__(self, paths: List[str], img_size: int = 384, is_train: bool = True):
        self.paths = paths
        if is_train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.85, 1.25)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB"))


def prepare_unlabeled_pool(
    cache_dir: str,
    max_images: int = 6000,
    sources: tuple[tuple[str, float], ...] = (("1aurent/ADE20K", 0.50), ("detection-datasets/coco", 0.50)),
    val_count: int = 300,
) -> tuple[List[str], List[str]]:
    """
    Cache unlabeled RGB images as JPEGs on local fast SSD (/content/...).
    Mixes diverse indoor/outdoor scenes (ADE20K + COCO) strictly WITHOUT labels.
    """
    from datasets import load_dataset

    img_dir = Path(cache_dir) / "imgs"
    manifest = Path(cache_dir) / f"manifest_mix_{max_images}.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if len(data["train"]) >= max_images - val_count - 50:
            print(f"[Data] Reusing cached {len(data['train'])} train + {len(data['val'])} val images from {cache_dir}", flush=True)
            return data["train"], data["val"]

    img_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    paths: List[str] = []
    for src_name, frac in sources:
        quota = int(round(max_images * frac))
        print(f"[Data] Caching up to {quota} unlabeled RGB images from {src_name}...", flush=True)
        ds = load_dataset(src_name, split="train", streaming=True)
        taken = 0
        for item in ds:
            if taken >= quota or len(paths) >= max_images:
                break
            im = item.get("image") or item.get("img")
            if im is None:
                continue
            im = im.convert("RGB")
            if max(im.size) > 512:
                im.thumbnail((512, 512), Image.BICUBIC)
            out_p = img_dir / f"{len(paths):06d}.jpg"
            im.save(out_p, quality=92)
            paths.append(str(out_p))
            taken += 1
            if len(paths) % 2000 == 0:
                print(f"  cached {len(paths)}/{max_images} imgs ({time.time()-t0:.1f}s)", flush=True)

    # Deterministic split into train & unlabeled monitor val
    rng = random.Random(20261123)
    rng.shuffle(paths)
    val_paths = paths[:val_count]
    train_paths = paths[val_count:]
    manifest.write_text(json.dumps({"train": train_paths, "val": val_paths}), encoding="utf-8")
    print(f"[Data] Ready: {len(train_paths)} train + {len(val_paths)} val unlabeled images in {time.time()-t0:.1f}s", flush=True)
    return train_paths, val_paths


def load_or_fit_phis(
    stats_path: str,
    teachers: HeterogeneousTeacherSuite,
    image_paths: List[str],
    n_samples: int = 1500,
    batch_size: int = 16,
    device: str = "cuda",
) -> Dict[str, PHISParams]:
    """Fit exact Theorem 2.1 PHI-S stats once on unlabeled images and cache to disk."""
    p = Path(stats_path)
    if p.exists():
        raw = torch.load(p, map_location="cpu", weights_only=False)
        print(f"[PHI-S] Loaded cached PHI-S stats from {stats_path}", flush=True)
        return {k: PHISParams.from_state_dict(v).to(device) for k, v in raw["params"].items()}

    print(f"[PHI-S] Fitting exact PHI-S statistics on {min(n_samples, len(image_paths))} unlabeled images...", flush=True)
    t0 = time.time()
    sub_paths = image_paths[:n_samples]
    ds = ImageFolderListDataset(sub_paths, img_size=384, is_train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    accs = {k: RunningFeatureStats(spec["dim"]) for k, spec in teachers.FEATURE_SPECS.items()}
    sample_buf: Dict[str, List[torch.Tensor]] = {k: [] for k in accs}

    with torch.no_grad():
        for step, imgs in enumerate(dl):
            imgs = imgs.to(device, non_blocking=True)
            feats = teachers.extract(imgs)
            for k, f in feats.items():
                if f.ndim == 4:
                    # Subsample spatial tokens by stride 2x2 for fast exact covariance
                    f_sub = f[:, ::2, ::2, :]
                    accs[k].update(f_sub)
                    if step < 4:
                        sample_buf[k].append(f_sub.reshape(-1, f.shape[-1]).cpu())
                else:
                    accs[k].update(f)
                    if step < 8:
                        sample_buf[k].append(f.cpu())

    params_cpu: Dict[str, PHISParams] = {}
    verif: Dict[str, Dict] = {}
    for k, acc in accs.items():
        mean, cov = acc.finalize()
        pr = fit_phis_from_stats(mean, cov)
        params_cpu[k] = pr
        chk = verify_phis_exactness(torch.cat(sample_buf[k], dim=0), pr)
        verif[k] = chk
        print(
            f"  [{k:10s}] C={mean.shape[0]:4d} phi={pr.phi:.4f} (phi²={pr.raw_var_mean:.5f}) "
            f"raw_var=[{pr.raw_var_min:.5f}, {pr.raw_var_max:.2f}] "
            f"cos_err={chk['max_cosine_err']:.2e} inv_err={chk['max_inverse_err']:.2e}",
            flush=True,
        )

    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "params": {k: v.state_dict() for k, v in params_cpu.items()},
            "verification": verif,
            "n_samples": len(sub_paths),
        },
        p,
    )
    print(f"[PHI-S] Saved stats to {stats_path} in {time.time()-t0:.1f}s", flush=True)
    return {k: v.to(device) for k, v in params_cpu.items()}


@torch.no_grad()
def evaluate_zero_shot_pets(
    model: RADIOStage1Model,
    teachers: HeterogeneousTeacherSuite,
    phis_params: Optional[Dict[str, PHISParams]],
    loss_mode: str,
    zs_cache: Dict,
    device: str = "cuda",
    max_eval: int = 1000,
) -> Dict[str, float]:
    """
    Evaluate Zero-Shot Open-Vocabulary Classification on Oxford-IIIT Pet
    (37 fine-grained dog/cat breeds) via Stage-1 SigLIP Summary Adaptor (+ PHI-S
    inverse) -> frozen SigLIP Text Encoder. Zero downstream fine-tuning!
    """
    from datasets import load_dataset

    if "loader" not in zs_cache:
        ds = load_dataset("timm/oxford-iiit-pet", split="test")
        if max_eval and len(ds) > max_eval:
            ds = ds.shuffle(seed=20261123).select(range(max_eval))
        raw_names = ds.features["label"].names
        class_names = [n.replace("_", " ") for n in raw_names]
        tf = transforms.Compose([
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

        class _ZSDS(Dataset):
            def __len__(self):
                return len(ds)
            def __getitem__(self, idx):
                item = ds[idx]
                return tf(item["image"].convert("RGB")), int(item["label"])

        zs_cache["loader"] = DataLoader(_ZSDS(), batch_size=32, shuffle=False, num_workers=2)
        zs_cache["text_embeds"] = teachers.encode_siglip_texts(class_names)  # [37, 1152]

        # Compute SigLIP-SO400M teacher upper bound once (SigLIP-only, fast & low VRAM!)
        correct_t, total_t = 0, 0
        for imgs, labels in zs_cache["loader"]:
            imgs = imgs.to(device)
            t_emb = teachers.extract_siglip_summary(imgs)
            t_emb = F.normalize(t_emb, dim=-1)
            logits = t_emb @ zs_cache["text_embeds"].T
            correct_t += int((logits.argmax(dim=-1).cpu() == labels).sum().item())
            total_t += len(labels)
        zs_cache["teacher_top1"] = 100.0 * correct_t / total_t
        print(
            f"[ZeroShot] SigLIP-SO400M teacher upper bound on Oxford-IIIT Pet 37-cls ({total_t} imgs): "
            f"{zs_cache['teacher_top1']:.2f}%",
            flush=True,
        )

    model.eval()
    text_embeds = zs_cache["text_embeds"]
    correct, total = 0, 0
    for imgs, labels in zs_cache["loader"]:
        imgs = imgs.to(device)
        out = model.student.forward_backbone(imgs, return_pyramid=False)
        pred_sig = model.adaptors["siglip_sum"](out["summary"]).float()
        if loss_mode == "phis_dual" and phis_params is not None:
            pred_sig = phis_params["siglip_sum"].inverse(pred_sig)
        pred_sig = F.normalize(pred_sig, dim=-1)
        logits = pred_sig @ text_embeds.T
        correct += int((logits.argmax(dim=-1).cpu() == labels).sum().item())
        total += len(labels)
    acc = 100.0 * correct / total
    return {
        "zs_pets37_top1": round(acc, 2),
        "zs_teacher_top1": round(zs_cache["teacher_top1"], 2),
        "zs_retention_pct": round(100.0 * acc / zs_cache["teacher_top1"], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=str, required=True, help="Run name, e.g., E2_raw_mse or E3_phis_dual")
    parser.add_argument("--loss-mode", type=str, choices=["raw_mse", "phis_dual"], default="phis_dual")
    parser.add_argument("--max-images", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-4)
    parser.add_argument("--lr-adaptor", type=float, default=6e-4)
    parser.add_argument("--cos-beta", type=float, default=0.7)
    parser.add_argument("--multi-res", action="store_true", default=True)
    parser.add_argument("--no-multi-res", action="store_false", dest="multi_res")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="/content/cache_ade20k")
    parser.add_argument("--out-dir", type=str, default="/content/outputs_stage1")
    parser.add_argument("--eval-zs", action="store_true", default=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = "cuda"
    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

    out_dir = Path(args.out_dir) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Stage 1 Run: {args.arm} | mode={args.loss_mode} | multi_res={args.multi_res} | epochs={args.epochs} ===", flush=True)

    train_paths, val_paths = prepare_unlabeled_pool(
        args.data_dir,
        max_images=args.max_images,
        val_count=min(400, max(64, args.max_images // 8)),
    )
    teachers = HeterogeneousTeacherSuite(device=device, dtype=amp_dtype)

    phis_stats_path = str(Path(args.out_dir) / "phis_stats.pt")
    phis_params = load_or_fit_phis(phis_stats_path, teachers, train_paths, n_samples=1500, device=device)

    model = RADIOStage1Model(teachers.FEATURE_SPECS, pretrained=True, drop_path_rate=0.05).to(device)
    backbone_params = list(model.student.parameters())
    adaptor_params = list(model.adaptors.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 0.05},
            {"params": adaptor_params, "lr": args.lr_adaptor, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    train_ds = ImageFolderListDataset(train_paths, img_size=384, is_train=True)
    val_ds = ImageFolderListDataset(val_paths, img_size=384, is_train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    total_steps = args.epochs * len(train_dl)
    warmup_steps = max(1, len(train_dl) // 2)  # 0.5 epoch warmup

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    res_choices = [256, 320, 384] if args.multi_res else [384]
    zs_cache: Dict = {}
    history: List[Dict] = []

    global_step = 0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        running_loss = 0.0

        for step, imgs in enumerate(train_dl):
            imgs = imgs.to(device, non_blocking=True)
            # Multi-resolution synchronous training (RADIOv2.5):
            # resize student input to chosen resolution while all teachers see the exact same image batch
            stu_res = random.choice(res_choices)
            stu_imgs = F.interpolate(imgs, size=(stu_res, stu_res), mode="bilinear", align_corners=False) if stu_res != imgs.shape[-1] else imgs

            with torch.no_grad():
                raw_targets = teachers.extract(imgs)
                target_shapes = {k: tuple(v.shape) for k, v in raw_targets.items()}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                preds = model(stu_imgs, target_shapes)
                total_loss, _, _ = compute_stage1_losses(
                    preds,
                    raw_targets,
                    phis_params=phis_params if args.loss_mode == "phis_dual" else None,
                    loss_mode=args.loss_mode,
                    cos_beta=args.cos_beta,
                )

            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            scheduler.step()
            running_loss += float(total_loss.item())
            global_step += 1
            if (step + 1) % 20 == 0 or (step + 1) == len(train_dl):
                print(
                    f"  [Ep {ep:02d}/{args.epochs} step {step+1:03d}/{len(train_dl):03d}] "
                    f"loss={running_loss/(step+1):.4f} res={stu_res} ({time.time()-t_ep:.1f}s)",
                    flush=True,
                )

        # End-of-epoch validation: per-feature fidelity + per-teacher backbone gradient norms!
        model.eval()
        val_acc: Dict[str, float] = {}
        n_vb = 0
        n_gb = 0
        grad_diag: Dict[str, float] = {}
        for v_step, imgs in enumerate(val_dl):
            imgs = imgs.to(device, non_blocking=True)
            with torch.no_grad():
                raw_targets = teachers.extract(imgs)
                target_shapes = {k: tuple(v.shape) for k, v in raw_targets.items()}

            if v_step < 4:
                # Measure exact per-teacher gradient norms on shared backbone (FP32)
                optimizer.zero_grad(set_to_none=True)
                preds = model(imgs, target_shapes)
                _, t_losses, m = compute_stage1_losses(
                    preds,
                    raw_targets,
                    phis_params=phis_params if args.loss_mode == "phis_dual" else None,
                    loss_mode=args.loss_mode,
                    cos_beta=args.cos_beta,
                )
                gd = measure_teacher_backbone_grads(model, t_losses)
                for gk, gv in gd.items():
                    grad_diag[gk] = grad_diag.get(gk, 0.0) + gv
                n_gb += 1
                optimizer.zero_grad(set_to_none=True)
            else:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    preds = model(imgs, target_shapes)
                    _, _, m = compute_stage1_losses(
                        preds,
                        raw_targets,
                        phis_params=phis_params if args.loss_mode == "phis_dual" else None,
                        loss_mode=args.loss_mode,
                        cos_beta=args.cos_beta,
                    )
            for mk, mv in m.items():
                val_acc[mk] = val_acc.get(mk, 0.0) + mv
            n_vb += 1

        val_avg = {k: round(v / max(1, n_vb), 4) for k, v in val_acc.items()}
        grad_avg = {k: round(v / max(1, n_gb), 4) for k, v in grad_diag.items()}

        row = {
            "epoch": ep,
            "train_loss": round(running_loss / max(1, len(train_dl)), 4),
            "epoch_sec": round(time.time() - t_ep, 1),
            "val": val_avg,
            "grads": grad_avg,
        }

        if args.eval_zs and (ep in (1, args.epochs // 2, args.epochs)):
            zs = evaluate_zero_shot_pets(
                model, teachers, phis_params, args.loss_mode, zs_cache, device=device
            )
            row["zero_shot"] = zs

        history.append(row)
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={row['train_loss']:.4f} ({row['epoch_sec']}s) | "
            f"cos: sig={val_avg.get('siglip_sum_cos',0):.3f}/{val_avg.get('siglip_pat_cos',0):.3f} "
            f"dino={val_avg.get('dino_cls_cos',0):.3f}/{val_avg.get('dino_pat_cos',0):.3f} "
            f"dav2={val_avg.get('dav2_pat_cos',0):.3f} | "
            f"grad_ratio={grad_avg.get('grad_max_min_ratio', 0):.2f}x"
            + (f" | ZS-Pets37={row['zero_shot']['zs_pets37_top1']:.2f}%" if "zero_shot" in row else ""),
            flush=True,
        )

        # Save latest checkpoint every epoch
        torch.save(
            {
                "args": vars(args),
                "epoch": ep,
                "backbone_state_dict": model.student.state_dict(),
                "siglip_sum_adaptor": model.adaptors["siglip_sum"].state_dict(),
                "history": history,
            },
            out_dir / "student_last.pt",
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"=== Finished Stage 1 ({args.arm}) -> saved to {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
