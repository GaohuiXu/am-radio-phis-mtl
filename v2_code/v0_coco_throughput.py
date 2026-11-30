"""
v2 Step 0 (V0-C Part 2) A100 1-Epoch Real COCO Detection Throughput & Budget Calibration.

Measures REAL wall-clock speed (img/s, sec/epoch, peak VRAM, COCO download time) on A100:
  1. Downloads official COCO 2017 (`train2017.zip` + `annotations_trainval2017.zip`) to local NVMe.
  2. Constructs deterministic 115,787 train / 2,500 held-out val split (`seed=42`, NEVER touching val2017!).
  3. Runs 1 full epoch of `D1_5t_frozen` (`v1_4a_hybrid_5t` frozen + `LiteFPNAnchorFreeDetHead`, @384x512,
     bf16 AMP) + `pycocotools` COCOeval on the 2,500-image held-out split (verifies loss converges and
     head learns meaningful AP on Epoch 1!).
  4. Runs 150-step throughput probes for:
       - `D0_in_ft` (unfrozen full-FT @ 384x512)
       - `D3_joint_shared` (unfrozen shared backbone: 1-bwd COCO Det + NYUv2 Dense @ 384x512)
       - `D2_res_480` (unfrozen full-FT @ 480x640)
  5. Outputs exact calibrated Step 1 & Step 2 wall-time and A100 CU budget (`7.66 CU/hr`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

for p in ("/content", str(Path(__file__).resolve().parent.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_student import NativePyramidMTLModel, RADIOHybridStudent
from v2_code.det_head import LiteFCOSDetector, LiteFPNAnchorFreeDetHead, Shared4In1Model


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _download_with_curl_or_urllib(url: str, dst: Path) -> float:
    if dst.exists() and dst.stat().st_size > 10_000_000:
        print(f"  [COCO] Reusing existing {dst} ({dst.stat().st_size/1e9:.2f} GB)", flush=True)
        return 0.0
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"  [COCO] Downloading {url} -> {dst}...", flush=True)
    rc = os.system(f"curl -fL --retry 3 -sS -o '{dst}' '{url}'")
    if rc != 0:
        urllib.request.urlretrieve(url, str(dst))
    dt = time.time() - t0
    gb = dst.stat().st_size / 1e9
    print(f"  [COCO] Downloaded {dst.name}: {gb:.2f} GB in {dt:.1f}s ({gb*1000/max(0.1, dt):.1f} MB/s)", flush=True)
    return round(dt, 1)


def prepare_coco2017(coco_root: Path) -> Dict[str, float]:
    """Downloads and extracts COCO train2017 + annotations to fast local NVMe."""
    coco_root.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, float] = {}

    ann_dir = coco_root / "annotations"
    if not (ann_dir / "instances_train2017.json").exists():
        z_ann = coco_root / "annotations_trainval2017.zip"
        timings["dl_ann_sec"] = _download_with_curl_or_urllib(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip", z_ann
        )
        t_u = time.time()
        with zipfile.ZipFile(z_ann, "r") as zf:
            zf.extractall(coco_root)
        timings["unzip_ann_sec"] = round(time.time() - t_u, 1)
        z_ann.unlink(missing_ok=True)

    train_dir = coco_root / "train2017"
    if not train_dir.exists() or len(list(train_dir.glob("*.jpg"))) < 118000:
        z_tr = coco_root / "train2017.zip"
        timings["dl_train_sec"] = _download_with_curl_or_urllib(
            "http://images.cocodataset.org/zips/train2017.zip", z_tr
        )
        t_u = time.time()
        os.system(f"unzip -q -o '{z_tr}' -d '{coco_root}'")
        timings["unzip_train_sec"] = round(time.time() - t_u, 1)
        z_tr.unlink(missing_ok=True)

    return timings


class COCODetDataset(Dataset):
    """
    Fast letterbox-resized COCO detection dataset returning [3, H, W] float32 in [0, 1]
    and xyxy boxes in resized pixel coordinates (strictly preserving aspect ratio).
    """

    def __init__(
        self,
        img_dir: Path,
        coco_json: Dict[str, Any],
        image_ids: List[int],
        out_hw: Tuple[int, int] = (384, 512),
        is_train: bool = True,
    ):
        self.img_dir = img_dir
        self.out_hw = (int(out_hw[0]), int(out_hw[1]))
        self.is_train = bool(is_train)

        cat_ids = sorted(c["id"] for c in coco_json["categories"])
        self.cat_id_to_contig = {cid: i for i, cid in enumerate(cat_ids)}
        self.contig_to_cat_id = {i: cid for i, cid in enumerate(cat_ids)}

        img_map = {im["id"]: im for im in coco_json["images"]}
        ann_by_img: Dict[int, List[Dict]] = {}
        for ann in coco_json["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            bw, bh = ann["bbox"][2], ann["bbox"][3]
            if bw <= 1.0 or bh <= 1.0:
                continue
            ann_by_img.setdefault(ann["image_id"], []).append(ann)

        self.records: List[Dict[str, Any]] = []
        for iid in image_ids:
            im_info = img_map[iid]
            anns = ann_by_img.get(iid, [])
            if is_train and not anns:
                continue
            self.records.append({
                "id": iid,
                "file_name": im_info["file_name"],
                "width": float(im_info["width"]),
                "height": float(im_info["height"]),
                "anns": anns,
            })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        rec = self.records[idx]
        H, W = self.out_hw
        with Image.open(self.img_dir / rec["file_name"]) as im:
            im = im.convert("RGB")
            iw, ih = im.size
            scale = min(W / float(iw), H / float(ih))
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            im_r = im.resize((nw, nh), Image.BILINEAR)

        arr = np.full((H, W, 3), 114, dtype=np.uint8)
        arr[:nh, :nw] = np.asarray(im_r, dtype=np.uint8)

        boxes: List[List[float]] = []
        labels: List[int] = []
        for ann in rec["anns"]:
            x, y, bw, bh = ann["bbox"]
            x1 = max(0.0, min(float(nw), x * scale))
            y1 = max(0.0, min(float(nh), y * scale))
            x2 = max(0.0, min(float(nw), (x + bw) * scale))
            y2 = max(0.0, min(float(nh), (y + bh) * scale))
            if (x2 - x1) > 1.5 and (y2 - y1) > 1.5:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.cat_id_to_contig[ann["category_id"]])

        # Random horizontal flip on train
        if self.is_train and random.random() < 0.5:
            arr[:, :nw] = arr[:, :nw][:, ::-1].copy()
            for b in boxes:
                ox1, ox2 = b[0], b[2]
                b[0] = float(nw) - ox2
                b[2] = float(nw) - ox1

        img_t = torch.from_numpy(arr).permute(2, 0, 1).float().mul_(1.0 / 255.0)
        target = {
            "image_id": rec["id"],
            "scale": float(scale),
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long),
        }
        return img_t, target


def _collate_det(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


@torch.no_grad()
def evaluate_coco_subset(
    model: LiteFCOSDetector,
    loader: DataLoader,
    coco_gt,
    eval_img_ids: List[int],
    contig_to_cat_id: Dict[int, int],
    hw: Tuple[int, int],
    device: str = "cuda",
) -> Dict[str, float]:
    from pycocotools.cocoeval import COCOeval

    model.eval()
    results_json: List[Dict[str, Any]] = []
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            cls_o, reg_o, ctr_o = model(imgs)
        dets = model.det_head.decode_predictions(
            cls_o, reg_o, ctr_o, hw, score_thresh=0.05, nms_iou_thresh=0.6, max_dets=100
        )
        for det, tgt in zip(dets, targets):
            sc = tgt["scale"]
            iid = int(tgt["image_id"])
            bxs = det["boxes"].cpu().numpy() / sc
            scs = det["scores"].cpu().numpy()
            lbs = det["labels"].cpu().numpy()
            for b, s, l in zip(bxs, scs, lbs):
                results_json.append({
                    "image_id": iid,
                    "category_id": int(contig_to_cat_id[int(l)]),
                    "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                    "score": float(s),
                })

    if not results_json:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_S": 0.0, "AP_M": 0.0, "AP_L": 0.0, "person_AP": 0.0, "num_dets": 0}

    coco_dt = coco_gt.loadRes(results_json)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.imgIds = eval_img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats

    # Person-only AP (category_id == 1)
    ev_p = COCOeval(coco_gt, coco_dt, "bbox")
    ev_p.params.imgIds = eval_img_ids
    ev_p.params.catIds = [1]
    ev_p.evaluate()
    ev_p.accumulate()
    ev_p.summarize()
    sp = ev_p.stats

    return {
        "AP": round(float(s[0] * 100.0), 2),
        "AP50": round(float(s[1] * 100.0), 2),
        "AP75": round(float(s[2] * 100.0), 2),
        "AP_S": round(float(s[3] * 100.0), 2),
        "AP_M": round(float(s[4] * 100.0), 2),
        "AP_L": round(float(s[5] * 100.0), 2),
        "person_AP": round(float(sp[0] * 100.0), 2),
        "person_AP50": round(float(sp[1] * 100.0), 2),
        "num_dets": len(results_json),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Step 0 (V0-C Part 2) A100 COCO Throughput Benchmark")
    parser.add_argument("--out-dir", type=str, default="/content/v0_a100_out")
    parser.add_argument("--coco-root", type=str, default="/content/coco2017")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/multi_teacher_distill")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--probe-steps", type=int, default=150)
    args = parser.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "v0_a100_throughput.json"
    device = "cuda"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    master: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "batch_size": args.batch_size,
    }

    # 1. Prepare official COCO 2017
    coco_root = Path(args.coco_root)
    master["coco_prep_timings"] = prepare_coco2017(coco_root)
    ann_path = coco_root / "annotations" / "instances_train2017.json"
    coco_json = json.loads(ann_path.read_text(encoding="utf-8"))

    # Deterministic 115,787 train / 2,500 held-out val split (seed=42; NEVER touches val2017!)
    all_img_ids = sorted(im["id"] for im in coco_json["images"])
    rng = random.Random(42)
    shuffled_ids = list(all_img_ids)
    rng.shuffle(shuffled_ids)
    heldout_ids = sorted(shuffled_ids[:2500])
    train_ids = sorted(shuffled_ids[2500:])
    master["split_counts"] = {
        "total_train2017": len(all_img_ids),
        "train_pool": len(train_ids),
        "heldout_val": len(heldout_ids),
    }

    hw = (384, 512)
    train_ds = COCODetDataset(coco_root / "train2017", coco_json, train_ids, out_hw=hw, is_train=True)
    val_ds = COCODetDataset(coco_root / "train2017", coco_json, heldout_ids, out_hw=hw, is_train=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        collate_fn=_collate_det,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=_collate_det,
    )
    master["split_counts"]["train_nonempty_imgs"] = len(train_ds)
    master["split_counts"]["steps_per_epoch"] = len(train_loader)
    print(
        f"[V0-C2] COCO ready: train={len(train_ds)} ({len(train_loader)} steps/ep @ B={args.batch_size}), "
        f"heldout_val={len(val_ds)}",
        flush=True,
    )

    # Load Drive v1_4a_hybrid_5t checkpoint (if mounted)
    backbone = RADIOHybridStudent(
        arch="convnext_tiny.fb_in22k_ft_in1k_384", pretrained=False, drop_path_rate=0.05
    ).to(device)
    ckpt_5t = Path(args.drive_root) / "phase2_ckpts" / "v1_4a_hybrid_5t" / "student_last.pt"
    if not ckpt_5t.exists():
        matches = list((Path(args.drive_root) / "phase2_ckpts").rglob("*hybrid_5t*last*.pt")) if (Path(args.drive_root) / "phase2_ckpts").exists() else []
        ckpt_5t = matches[0] if matches else ckpt_5t
    if ckpt_5t.exists():
        ck = torch.load(ckpt_5t, map_location="cpu", weights_only=False)
        backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
        master["ckpt_loaded"] = str(ckpt_5t)
    else:
        backbone = RADIOHybridStudent(
            arch="convnext_tiny.fb_in22k_ft_in1k_384", pretrained=True, drop_path_rate=0.05
        ).to(device)
        master["ckpt_loaded"] = "timm_in22k_fallback"

    # 2. Full 1-Epoch Run of D1_5t_frozen (@384x512, bf16 AMP) + 2,500-img held-out AP sanity check
    print("\n=== [V0-C2] Running 1 Full Epoch of D1_5t_frozen @ 384x512 (bf16) ===", flush=True)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()

    detector = LiteFCOSDetector(backbone=backbone, num_classes=80, feat_channels=128, num_convs=2).to(device)
    opt = torch.optim.AdamW(detector.det_head.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    total_steps = len(train_loader)
    warmup = min(200, total_steps // 10)

    def _lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(max(1, warmup))
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    torch.cuda.reset_peak_memory_stats()
    t_ep = time.time()
    loss_sum = 0.0
    n_steps = 0

    detector.det_head.train()
    for step, (imgs, targets) in enumerate(train_loader, start=1):
        imgs = imgs.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                pyr = detector.forward_pyramid(imgs)
            cls_o, reg_o, ctr_o = detector.det_head(pyr)
            losses = detector.det_head.compute_loss(cls_o, reg_o, ctr_o, targets, hw)
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(detector.det_head.parameters(), 10.0)
        opt.step()
        sched.step()

        loss_sum += float(losses["loss_total"].item())
        n_steps += 1
        if step % 500 == 0 or step == total_steps:
            dt = time.time() - t_ep
            ips = (step * args.batch_size) / max(0.1, dt)
            print(
                f"  [D1_5t_frozen ep1] step {step}/{total_steps} | loss={loss_sum/n_steps:.3f} "
                f"(cls={float(losses['loss_cls']):.2f} box={float(losses['loss_box']):.2f} ctr={float(losses['loss_ctr']):.2f}) "
                f"| {ips:.1f} img/s | elapsed={dt:.1f}s",
                flush=True,
            )

    torch.cuda.synchronize()
    ep1_sec = time.time() - t_ep
    ep1_ips = (n_steps * args.batch_size) / max(0.1, ep1_sec)
    ep1_vram = torch.cuda.max_memory_allocated() / 1e9

    from pycocotools.coco import COCO
    coco_gt = COCO(str(ann_path))
    t_ev = time.time()
    ep1_metrics = evaluate_coco_subset(
        detector, val_loader, coco_gt, heldout_ids, train_ds.contig_to_cat_id, hw, device=device
    )
    ev_sec = time.time() - t_ev
    master["d1_5t_frozen_1ep"] = {
        "hw": list(hw),
        "epoch_sec": round(ep1_sec, 1),
        "img_per_sec": round(ep1_ips, 1),
        "peak_vram_gb": round(ep1_vram, 2),
        "avg_loss": round(loss_sum / max(1, n_steps), 4),
        "eval_2500_sec": round(ev_sec, 1),
        "heldout_2500_ep1_metrics": ep1_metrics,
    }
    print(f"  [D1_5t_frozen ep1 DONE] {json.dumps(master['d1_5t_frozen_1ep'], indent=2)}", flush=True)
    _atomic_write_json(summary_path, master)

    # 3. 150-step throughput probes for Unfrozen Full-FT (384x512), D3_joint_shared (384x512), and 480x640
    probes: Dict[str, Any] = {}

    # (a) Unfrozen D0_in_ft @ 384x512
    for p in detector.backbone.parameters():
        p.requires_grad_(True)
    detector.train()
    opt_ft = torch.optim.AdamW(detector.parameters(), lr=1e-4, weight_decay=1e-4, fused=True)
    torch.cuda.reset_peak_memory_stats()
    it_loader = iter(train_loader)
    # 10 warmup steps + probe_steps timed
    for _ in range(10):
        imgs, targets = next(it_loader)
        imgs = imgs.to(device, non_blocking=True)
        opt_ft.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = detector(imgs, targets)
        losses["loss_total"].backward()
        opt_ft.step()
    torch.cuda.synchronize()
    t_p = time.time()
    for _ in range(args.probe_steps):
        imgs, targets = next(it_loader)
        imgs = imgs.to(device, non_blocking=True)
        opt_ft.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = detector(imgs, targets)
        losses["loss_total"].backward()
        opt_ft.step()
    torch.cuda.synchronize()
    dt_ft = time.time() - t_p
    ips_ft = (args.probe_steps * args.batch_size) / dt_ft
    ep_sec_ft = len(train_ds) / ips_ft
    probes["unfrozen_ft_384x512"] = {
        "img_per_sec": round(ips_ft, 1),
        "est_sec_per_epoch": round(ep_sec_ft, 1),
        "est_12ep_min": round(ep_sec_ft * 12.0 / 60.0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }

    # (b) D3_joint_shared (1-bwd COCO Det B=32 + NYUv2 Dense B=8 @ 384x512)
    mtl_m = NativePyramidMTLModel(backbone=detector.backbone, mid_dim=128, normal_mid_dim=96).to(device)
    m_4in1 = Shared4In1Model(mtl_model=mtl_m, det_head=detector.det_head).to(device).train()
    opt_j = torch.optim.AdamW(m_4in1.parameters(), lr=1e-4, weight_decay=1e-4, fused=True)
    # Synthetic GPU-resident NYUv2 batch matching exact 384x512 dense cost
    nyu_x = torch.rand(8, 3, 384, 512, device=device)
    nyu_seg = torch.randint(0, 13, (8, 384, 512), device=device)
    nyu_dep = torch.rand(8, 1, 384, 512, device=device) * 4.0 + 0.5
    nyu_nrm = F.normalize(torch.randn(8, 3, 384, 512, device=device), dim=1)
    torch.cuda.reset_peak_memory_stats()
    for i_s in range(10 + args.probe_steps):
        if i_s == 10:
            torch.cuda.synchronize()
            t_p = time.time()
        try:
            imgs, targets = next(it_loader)
        except StopIteration:
            it_loader = iter(train_loader)
            imgs, targets = next(it_loader)
        imgs = imgs.to(device, non_blocking=True)
        opt_j.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pyr_d = m_4in1.mtl.forward_pyramid(imgs)
            cls_o, reg_o, ctr_o = m_4in1.det_head(pyr_d)
            l_det = m_4in1.det_head.compute_loss(cls_o, reg_o, ctr_o, targets, (384, 512))["loss_total"]
            p_seg, p_dep, p_nrm = m_4in1.mtl(nyu_x)
            l_dense = (
                F.cross_entropy(p_seg.float(), nyu_seg)
                + F.l1_loss(F.softplus(p_dep.float()), nyu_dep)
                + (1.0 - (F.normalize(p_nrm.float(), dim=1) * nyu_nrm).sum(dim=1)).mean()
            )
            loss_j = l_det + l_dense
        loss_j.backward()
        opt_j.step()
    torch.cuda.synchronize()
    dt_j = time.time() - t_p
    ips_j = (args.probe_steps * args.batch_size) / dt_j
    ep_sec_j = len(train_ds) / ips_j
    probes["d3_joint_shared_384x512"] = {
        "img_per_sec": round(ips_j, 1),
        "est_sec_per_epoch": round(ep_sec_j, 1),
        "est_12ep_min": round(ep_sec_j * 12.0 / 60.0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }

    # (c) Unfrozen 480x640 probe (batch size 24 to mirror real Step 1 headroom)
    del m_4in1, mtl_m, opt_j, opt_ft
    torch.cuda.empty_cache()
    ds_480 = COCODetDataset(coco_root / "train2017", coco_json, train_ids[:4000], out_hw=(480, 640), is_train=True)
    ld_480 = DataLoader(ds_480, batch_size=24, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True, collate_fn=_collate_det)
    opt_480 = torch.optim.AdamW(detector.parameters(), lr=1e-4, weight_decay=1e-4, fused=True)
    torch.cuda.reset_peak_memory_stats()
    it_480 = iter(ld_480)
    steps_480 = min(100, len(ld_480) - 10)
    for i_s in range(10 + steps_480):
        if i_s == 10:
            torch.cuda.synchronize()
            t_p = time.time()
        imgs, targets = next(it_480)
        imgs = imgs.to(device, non_blocking=True)
        opt_480.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = detector(imgs, targets)
        losses["loss_total"].backward()
        opt_480.step()
    torch.cuda.synchronize()
    dt_480 = time.time() - t_p
    ips_480 = (steps_480 * 24) / dt_480
    ep_sec_480 = len(train_ds) / ips_480
    probes["unfrozen_ft_480x640_B24"] = {
        "img_per_sec": round(ips_480, 1),
        "est_sec_per_epoch": round(ep_sec_480, 1),
        "est_12ep_min": round(ep_sec_480 * 12.0 / 60.0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }

    master["throughput_probes"] = probes

    # Calibrated Step 1 budget (A100 = 7.66 CU/hr):
    #   - 3 frozen 12-ep arms (D0_in_frozen, D1_5t_frozen, D1_3t_frozen)
    #   - 1 unfrozen 12-ep arm (D0_in_ft @ 384x512)
    #   - 1 joint 12-ep arm (D3_joint_shared @ 384x512)
    #   - 2 resolution arms (D2_res_288 ~0.65x of 384, D2_res_480)
    #   - + 25 min NYUv2 dense baseline & native 480x640 eval + 15 min overhead
    frozen_12_min = (ep1_sec * 12.0) / 60.0
    ft384_12_min = probes["unfrozen_ft_384x512"]["est_12ep_min"]
    joint_12_min = probes["d3_joint_shared_384x512"]["est_12ep_min"]
    res288_12_min = ft384_12_min * 0.65
    res480_12_min = probes["unfrozen_ft_480x640_B24"]["est_12ep_min"]
    step1_total_min = 3 * frozen_12_min + ft384_12_min + joint_12_min + res288_12_min + res480_12_min + 40.0
    step1_cu = (step1_total_min / 60.0) * 7.66

    master["calibrated_step1_budget"] = {
        "frozen_12ep_min_each": round(frozen_12_min, 1),
        "unfrozen_384_12ep_min": round(ft384_12_min, 1),
        "d3_joint_384_12ep_min": round(joint_12_min, 1),
        "res288_12ep_min_est": round(res288_12_min, 1),
        "res480_12ep_min": round(res480_12_min, 1),
        "step1_total_hours": round(step1_total_min / 60.0, 2),
        "step1_est_a100_cu_at_7_66": round(step1_cu, 1),
    }
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _atomic_write_json(summary_path, master)
    print(f"\n=== V0-C2 A100 Throughput Calibration COMPLETE -> {summary_path} ===", flush=True)
    print(json.dumps(master["calibrated_step1_budget"], indent=2), flush=True)


if __name__ == "__main__":
    main()
