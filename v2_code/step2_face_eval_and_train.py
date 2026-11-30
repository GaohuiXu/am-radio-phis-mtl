"""
v2 Step 2 (V2-B): Face Detection + 5-Point Facial Landmarks Architectural Evaluation & Diagnostic.

Implements the complete Step 2 V2-B suite (strictly locked to 5-point landmarks):
  1. Path C Ultra-Light Face + 5-pt Bypass Evaluation:
       - `YuNet` (MIT, 0.053M; tested at 384x512 [0.330G], 640x640 [0.688G], and
         aspect-preserving max_side=640 via native OpenCV FaceDetectorYN)
       - `SCRFD-500M-KPS` (0.626M / 1.023G @ 640x640, non-commercial research ref,
         via ORT CUDA FP16 IOBinding, strictly asserting CUDAExecutionProvider)
     Evaluated on:
       (a) Official WIDER FACE `val` (3,226 images) using official `.mat` ignore masks
           (`wider_face_val.mat`, `wider_easy_val.mat`, `wider_medium_val.mat`,
           `wider_hard_val.mat`) -> Easy / Medium / Hard AP, PLUS indoor/non-crowd
           subsets (`min_side >= 24px`, `min_side >= 32px`, `<= 5 faces/img`).
       (b) `hfaus/CelebA_bbox_and_facepoints` `test` (2,000 images, zero train overlap)
           -> Detection Recall@0.5, 5-point `NME_io` (inter-ocular), `NME_box`
           (`sqrt(w*h)`), `FR@0.08`, and `FR@0.10`.
  2. Shared-Backbone Diagnostic `F_shared_head` (30 epochs — explicitly tagged as
     resolution & representation decay diagnostic, NEVER naive cross-schedule victory
     against 640-ep industrial models):
       - Lightweight P2-P4 (`s4/s8/s16`, 128-ch) Anchor-Free Face + 5-pt Head mounted
         on `D3_joint_shared` (`ConvNeXt-Tiny 5T`), trained jointly on WIDER FACE
         `train` (12,880 imgs, box loss) + CelebA `train` (4,000 imgs, box + 5-pt loss).
       - Three diagnostic arms:
           * `F_shared_frozen_384`: D3 backbone 100% frozen @ 384x512 (0% 4-task forgetting)
           * `F_shared_ft_384`:     D3 backbone unfrozen @ 384x512 (500-step bb LR hold) +
                                    post-FT 4-task forgetting audit on official COCO val2017
                                    Det & NYUv2 test @ 384x512!
           * `F_shared_frozen_480`: D3 backbone 100% frozen @ 480x640 (pure resolution gain)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms, generalized_box_iou_loss, sigmoid_focal_loss

for p in ("/content", str(Path(__file__).resolve().parent.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_student import NativePyramidMTLModel, RADIOHybridStudent
from phase0_fast_mtl import GPUNYUv2Bank
from stage2_mtl import NYUv2MetricTracker
from student_radio_v2 import _strip_compile_prefix
from train_stage2 import NYUv2MTLDataset, seed_everything
from v2_code.coco_fast_io import (
    COCODetDataset,
    _fast_unzip,
    collate_det,
    evaluate_coco_split,
    fast_download_file,
    hf_url,
    resolve_github_raw_urls,
    resolve_hf_url,
)
from v2_code.det_head import Shared4In1Model, _gn_groups


CONVNEXT_ARCH = "convnext_tiny.fb_in22k_ft_in1k_384"

FACE_ASSETS = {
    "yunet": {
        "urls": [
            hf_url("opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"),
            hf_url("pollen-robotics/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"),
        ],
        "filename": "face_detection_yunet_2023mar.onnx",
        "license": "MIT (OpenCV Zoo / libfacedetection)",
    },
    "scrfd_500m": {
        "urls": [
            "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
        ],
        "filename": "buffalo_sc.zip",
        "inner_onnx": "det_500m.onnx",
        "license": "Non-commercial research only (InsightFace pretrained weights)",
    },
    "wider_train": hf_url("datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip"),
    "wider_val": hf_url("datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip"),
    "wider_split": hf_url("datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip"),
    "wider_mat_base": "https://raw.githubusercontent.com/yakhyo/widerface_evaluation/main/ground_truth",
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


def _download_urls(urls: Sequence[str], dst: Path, timeout: int = 120) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    expanded: List[str] = []
    for raw_url in urls:
        resolved = resolve_hf_url(raw_url)
        for cand in resolve_github_raw_urls(resolved):
            if cand not in expanded:
                expanded.append(cand)
    last_err: Optional[Exception] = None
    for url in expanded:
        try:
            part = dst.with_suffix(dst.suffix + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
                shutil.copyfileobj(resp, f)
            os.replace(part, dst)
            return dst
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed downloading {dst.name}: {last_err}")


def _extract_onnx(zip_path: Path, inner_name: str, out_dir: Path) -> Path:
    out_p = out_dir / f"{zip_path.stem}_{inner_name}"
    if out_p.exists() and out_p.stat().st_size > 1024:
        return out_p
    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [m for m in zf.namelist() if m.endswith(inner_name)]
        if not matches:
            matches = [m for m in zf.namelist() if m.endswith(".onnx")]
        assert matches, f"No ONNX in {zip_path}"
        with zf.open(matches[0]) as src, open(out_p, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out_p


def _box_iou_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU between [N, 4] xyxy and [M, 4] xyxy."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    aa = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    ab = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-8)


def _nms_np(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.40) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-8)
        order = order[1:][iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


# ---------------------------------------------------------------------------
# WIDER FACE Data Prep & Exact Official `.mat` Evaluator (+ Indoor Subsets)
# ---------------------------------------------------------------------------


def prepare_wider_face(work_dir: Path, need_train: bool = True) -> Dict[str, Path]:
    wf_dir = work_dir / "wider_face"
    wf_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = wf_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Official .mat ground truth files (ignore masks for Easy/Medium/Hard)
    for mname in ("wider_face_val.mat", "wider_easy_val.mat", "wider_medium_val.mat", "wider_hard_val.mat"):
        _download_urls([f"{FACE_ASSETS['wider_mat_base']}/{mname}"], gt_dir / mname)

    split_dir = wf_dir / "wider_face_split"
    if not (split_dir / "wider_face_val_bbx_gt.txt").exists():
        z_sp = wf_dir / "wider_face_split.zip"
        fast_download_file(FACE_ASSETS["wider_split"], z_sp, num_workers=8, min_expected_bytes=1_000_000)
        _fast_unzip(z_sp, wf_dir)
        z_sp.unlink(missing_ok=True)

    val_imgs = wf_dir / "WIDER_val" / "images"
    if not val_imgs.exists():
        z_val = wf_dir / "WIDER_val.zip"
        fast_download_file(FACE_ASSETS["wider_val"], z_val, num_workers=16, min_expected_bytes=300_000_000)
        _fast_unzip(z_val, wf_dir)
        z_val.unlink(missing_ok=True)

    train_imgs = wf_dir / "WIDER_train" / "images"
    if need_train and not train_imgs.exists():
        z_tr = wf_dir / "WIDER_train.zip"
        fast_download_file(FACE_ASSETS["wider_train"], z_tr, num_workers=16, min_expected_bytes=1_200_000_000)
        _fast_unzip(z_tr, wf_dir)
        z_tr.unlink(missing_ok=True)

    return {
        "root": wf_dir,
        "gt_dir": gt_dir,
        "split_dir": split_dir,
        "val_imgs": val_imgs,
        "train_imgs": train_imgs,
    }


def parse_wider_bbx_txt(txt_path: Path) -> List[Dict[str, Any]]:
    """Parse wider_face_{train,val}_bbx_gt.txt -> list of {rel_path, boxes_xyxy, invalid}."""
    lines = [l.strip() for l in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    records: List[Dict[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n:
        rel_path = lines[i]
        i += 1
        if i >= n:
            break
        cnt = int(lines[i])
        i += 1
        boxes: List[List[float]] = []
        invalids: List[int] = []
        if cnt == 0:
            # WIDER format still puts one dummy line `0 0 0 0 0 0 0 0 0 0` when cnt==0
            if i < n and not lines[i].endswith(".jpg"):
                i += 1
        else:
            for _ in range(cnt):
                if i >= n:
                    break
                parts = lines[i].split()
                i += 1
                if len(parts) >= 4:
                    x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                    inv = int(parts[7]) if len(parts) >= 8 else 0
                    if w > 0.0 and h > 0.0:
                        boxes.append([x, y, x + w, y + h])
                        invalids.append(inv)
        records.append({"rel_path": rel_path, "boxes": boxes, "invalid": invalids})
    return records


def _voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _wider_eval_single_setting(
    preds_by_key: Dict[str, np.ndarray],
    gt_boxes_by_key: Dict[str, np.ndarray],
    keep_mask_by_key: Dict[str, np.ndarray],
    iou_thresh: float = 0.50,
    num_thresh: int = 1000,
) -> float:
    """
    Exact pure-NumPy implementation of official WIDER FACE evaluation (`yakhyo/widerface_evaluation`):
      - `keep_mask[g] == 1`: valid GT face for this setting (counts toward recall & TP).
      - `keep_mask[g] == 0`: ignored GT face (matching it does NOT count as TP and does NOT penalize FP!).
    """
    pr_info = np.zeros((num_thresh, 2), dtype=np.float64)
    total_gt = 0

    for key, gt_xyxy in gt_boxes_by_key.items():
        keep = keep_mask_by_key[key]
        total_gt += int(keep.sum())
        pred = preds_by_key.get(key)
        if pred is None or len(pred) == 0:
            continue
        # Sort predictions descending by score
        order = np.argsort(-pred[:, 4])
        pred = pred[order]
        scores = pred[:, 4]
        n_pred = len(pred)

        pred_recall = np.zeros(n_pred, dtype=np.float64)
        proposal_list = np.ones(n_pred, dtype=np.int32)

        if len(gt_xyxy) > 0:
            ious = _box_iou_np(pred[:, :4], gt_xyxy)  # [P, G]
            gt_matched = np.zeros(len(gt_xyxy), dtype=np.bool_)
            # Official WIDER FACE rule: first match each pred to max-IoU GT;
            # if max-IoU GT is ignored (keep==0), mark proposal_list[p] = -1 (ignore proposal!)
            # else if not yet matched, mark TP and gt_matched=True.
            for p_idx in range(n_pred):
                g_idx = int(np.argmax(ious[p_idx]))
                if ious[p_idx, g_idx] >= iou_thresh:
                    if keep[g_idx] == 0:
                        proposal_list[p_idx] = -1
                    elif not gt_matched[g_idx]:
                        gt_matched[g_idx] = True
                        pred_recall[p_idx] = 1.0

        # Cumulative valid proposals & recalls at 1000 score thresholds
        valid_prop_cum = np.cumsum(proposal_list != -1)
        recall_cum = np.cumsum(pred_recall)

        # Normalize score range to [0, 1] only if scores exceed [0, 1]; YuNet/SCRFD/FCOS are already in [0, 1]
        threshs = 1.0 - (np.arange(num_thresh, dtype=np.float64) + 1.0) / float(num_thresh)
        # Since `scores` is descending, count how many preds have score >= t via searchsorted on -scores
        neg_scores = -scores
        cnts = np.searchsorted(neg_scores, -threshs, side="right")  # number of preds >= t
        mask = cnts > 0
        idx_last = cnts[mask] - 1
        pr_info[mask, 0] += valid_prop_cum[idx_last]
        pr_info[mask, 1] += recall_cum[idx_last]

    if total_gt == 0:
        return 0.0
    prec = np.where(pr_info[:, 0] > 0, pr_info[:, 1] / np.maximum(pr_info[:, 0], 1e-12), 0.0)
    rec = pr_info[:, 1] / float(total_gt)
    return round(_voc_ap(rec, prec) * 100.0, 2)


def evaluate_wider_face_official(
    preds_by_rel: Dict[str, np.ndarray],
    gt_dir: Path,
) -> Dict[str, float]:
    """
    Evaluate predictions `{rel_path: [N, 5] (x1, y1, x2, y2, score)}` on official
    WIDER FACE val `.mat` Easy / Medium / Hard + indoor/non-crowd subsets.
    """
    gt_mat = loadmat(str(gt_dir / "wider_face_val.mat"))
    easy_mat = loadmat(str(gt_dir / "wider_easy_val.mat"))
    med_mat = loadmat(str(gt_dir / "wider_medium_val.mat"))
    hard_mat = loadmat(str(gt_dir / "wider_hard_val.mat"))

    facebox_list = gt_mat["face_bbx_list"]
    event_list = gt_mat["event_list"]
    file_list = gt_mat["file_list"]

    # Map stem (without .jpg) -> pred array
    preds_by_stem: Dict[str, np.ndarray] = {}
    for rel, arr in preds_by_rel.items():
        stem = Path(rel).stem
        preds_by_stem[stem] = arr

    gt_boxes_by_key: Dict[str, np.ndarray] = {}
    keep_easy: Dict[str, np.ndarray] = {}
    keep_med: Dict[str, np.ndarray] = {}
    keep_hard: Dict[str, np.ndarray] = {}
    keep_ge24: Dict[str, np.ndarray] = {}
    keep_ge32: Dict[str, np.ndarray] = {}
    keep_noncrowd: Dict[str, np.ndarray] = {}

    for ev_idx in range(len(event_list)):
        f_arr = file_list[ev_idx][0]
        b_arr = facebox_list[ev_idx][0]
        e_arr = easy_mat["gt_list"][ev_idx][0]
        m_arr = med_mat["gt_list"][ev_idx][0]
        h_arr = hard_mat["gt_list"][ev_idx][0]

        for j in range(len(f_arr)):
            stem = str(f_arr[j][0][0])
            gt_xywh = np.asarray(b_arr[j][0], dtype=np.float32).reshape(-1, 4)
            gt_xyxy = gt_xywh.copy()
            gt_xyxy[:, 2] = gt_xywh[:, 0] + gt_xywh[:, 2]
            gt_xyxy[:, 3] = gt_xywh[:, 1] + gt_xywh[:, 3]
            n_g = len(gt_xyxy)
            gt_boxes_by_key[stem] = gt_xyxy

            def _make_keep(mat_cell) -> np.ndarray:
                km = np.zeros(n_g, dtype=np.int32)
                if mat_cell.size > 0:
                    idxs = np.asarray(mat_cell, dtype=np.int64).reshape(-1) - 1
                    idxs = idxs[(idxs >= 0) & (idxs < n_g)]
                    km[idxs] = 1
                return km

            ke = _make_keep(e_arr[j][0])
            km = _make_keep(m_arr[j][0])
            kh = _make_keep(h_arr[j][0])
            keep_easy[stem] = ke
            keep_med[stem] = km
            keep_hard[stem] = kh

            # Indoor / size-filtered subsets derived from official Hard valid faces (`kh == 1`)
            min_side = np.minimum(gt_xywh[:, 2], gt_xywh[:, 3]) if n_g > 0 else np.zeros((0,), dtype=np.float32)
            keep_ge24[stem] = ((kh == 1) & (min_side >= 24.0)).astype(np.int32)
            keep_ge32[stem] = ((kh == 1) & (min_side >= 32.0)).astype(np.int32)
            keep_noncrowd[stem] = kh.copy() if int(kh.sum()) <= 5 else np.zeros(n_g, dtype=np.int32)

    return {
        "Easy_AP": _wider_eval_single_setting(preds_by_stem, gt_boxes_by_key, keep_easy),
        "Medium_AP": _wider_eval_single_setting(preds_by_stem, gt_boxes_by_key, keep_med),
        "Hard_AP": _wider_eval_single_setting(preds_by_stem, gt_boxes_by_key, keep_hard),
        "Indoor_ge24px_AP": _wider_eval_single_setting(preds_by_stem, gt_boxes_by_key, keep_ge24),
        "Indoor_ge32px_AP": _wider_eval_single_setting(preds_by_stem, gt_boxes_by_key, keep_ge32),
        "NonCrowd_le5_AP": _wider_eval_single_setting(preds_by_stem, gt_boxes_by_key, keep_noncrowd),
    }


# ---------------------------------------------------------------------------
# CelebA 5-Point Facial Landmark Dataset Prep & NME Evaluator
# ---------------------------------------------------------------------------


def prepare_celeba_5pt(work_dir: Path, n_train: int = 4000, n_test: int = 2000) -> Dict[str, Any]:
    """
    Download official CelebA aligned images + 5-point landmarks + official split directly
    from `Yuehao/celeba` raw files on HuggingFace (zero deprecated HF dataset scripts!).
    Extracts only the requested `n_test` (partition=2) & `n_train` (partition=0) portraits
    in memory, pads each 178x218 portrait with a 60px gray border (298x338) so full face
    contours sit naturally inside frame, and derives anatomical forehead-to-chin bboxes.
    Canonical 5-point order: [left_eye, right_eye, nose, left_mouth, right_mouth].
    """
    cache_dir = work_dir / "celeba_5pt"
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if len(meta.get("test", [])) >= min(1500, n_test) and len(meta.get("train", [])) >= min(3000, n_train):
            return meta

    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_base = hf_url("datasets/Yuehao/celeba/resolve/main")
    lm_txt = _download_urls([f"{hf_base}/list_landmarks_align_celeba.txt"], cache_dir / "list_landmarks_align_celeba.txt")
    part_txt = _download_urls([f"{hf_base}/list_eval_partition.txt"], cache_dir / "list_eval_partition.txt")
    img_zip = cache_dir / "img_align_celeba.zip"
    fast_download_file(f"{hf_base}/img_align_celeba.zip", img_zip, num_workers=16, min_expected_bytes=1_000_000_000)

    # Parse official train(0) / val(1) / test(2) partitions
    partitions: Dict[str, int] = {}
    for line in part_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        ps = line.strip().split()
        if len(ps) == 2 and ps[0].endswith(".jpg"):
            partitions[ps[0]] = int(ps[1])

    # Parse official 5-point landmarks
    landmarks_by_file: Dict[str, List[List[float]]] = {}
    for line in lm_txt.read_text(encoding="utf-8", errors="ignore").splitlines()[2:]:
        ps = line.strip().split()
        if len(ps) == 11 and ps[0].endswith(".jpg"):
            vals = [float(v) for v in ps[1:]]
            landmarks_by_file[ps[0]] = [
                [vals[0], vals[1]],  # left_eye
                [vals[2], vals[3]],  # right_eye
                [vals[4], vals[5]],  # nose
                [vals[6], vals[7]],  # left_mouth
                [vals[8], vals[9]],  # right_mouth
            ]

    test_files = sorted(f for f, p in partitions.items() if p == 2 and f in landmarks_by_file)[:n_test]
    train_files = sorted(f for f, p in partitions.items() if p == 0 and f in landmarks_by_file)[:n_train]
    meta: Dict[str, Any] = {"dataset": "Yuehao/celeba (img_align_celeba + 60px pad, official split)", "train": [], "test": []}

    pad = 60
    with zipfile.ZipFile(img_zip, "r") as zf:
        # Build lookup basename -> exact zip member path
        zip_map: Dict[str, str] = {}
        for m in zf.namelist():
            if m.endswith(".jpg"):
                zip_map[os.path.basename(m)] = m

        for split_key, file_list in (("test", test_files), ("train", train_files)):
            sub_dir = cache_dir / split_key
            sub_dir.mkdir(parents=True, exist_ok=True)
            saved = 0
            for fn in file_list:
                member = zip_map.get(fn)
                if member is None:
                    continue
                raw_bytes = zf.read(member)
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                ow, oh = im.size
                cw, ch = ow + 2 * pad, oh + 2 * pad
                canvas = Image.new("RGB", (cw, ch), (114, 114, 114))
                canvas.paste(im, (pad, pad))

                pts = [[p[0] + pad, p[1] + pad] for p in landmarks_by_file[fn]]
                pts_np = np.asarray(pts, dtype=np.float32)
                eye_d = float(np.linalg.norm(pts_np[0] - pts_np[1]))
                if eye_d < 4.0:
                    continue
                # Anatomical forehead-to-chin face bbox envelope matching WIDER/YuNet/SCRFD convention
                x1 = max(0.0, float(pts_np[:, 0].min()) - 0.65 * eye_d)
                y1 = max(0.0, float(pts_np[:, 1].min()) - 1.15 * eye_d)
                x2 = min(float(cw), float(pts_np[:, 0].max()) + 0.65 * eye_d)
                y2 = min(float(ch), float(pts_np[:, 1].max()) + 0.90 * eye_d)

                out_name = f"{split_key}_{saved:05d}.jpg"
                canvas.save(sub_dir / out_name, quality=95)
                meta[split_key].append({
                    "path": str(sub_dir / out_name),
                    "w": cw,
                    "h": ch,
                    "box_xyxy": [x1, y1, x2, y2],
                    "kps_5pt": pts,
                })
                saved += 1
            print(f"    -> Cached {saved} CelebA-5pt {split_key} images (from Yuehao/celeba)", flush=True)

    img_zip.unlink(missing_ok=True)
    _atomic_write_json(meta_path, meta)
    return meta


def compute_5pt_nme(
    preds_per_sample: List[Optional[Tuple[np.ndarray, np.ndarray]]],
    gt_records: List[Dict[str, Any]],
    iou_thr: float = 0.30,
) -> Dict[str, Any]:
    """
    Evaluate 5-point facial landmarks with automatic eye/mouth order alignment check
    (prevents silent viewer-left vs subject-left swap between YuNet / SCRFD / CelebA!).
      preds_per_sample[i]: None or (boxes [N, 5], kps [N, 5, 2])
    """
    matched_pairs: List[Tuple[np.ndarray, np.ndarray, List[float]]] = []
    n_iou05 = 0
    n_total = len(gt_records)

    for pred, rec in zip(preds_per_sample, gt_records):
        if pred is None:
            continue
        boxes, kps = pred
        if len(boxes) == 0:
            continue
        gt_b = np.array([rec["box_xyxy"]], dtype=np.float32)
        ious = _box_iou_np(boxes[:, :4], gt_b)[:, 0]
        best = int(np.argmax(ious))
        if ious[best] >= 0.50:
            n_iou05 += 1
        if ious[best] >= iou_thr:
            matched_pairs.append((kps[best].astype(np.float32), np.array(rec["kps_5pt"], dtype=np.float32), rec["box_xyxy"]))

    recall_03 = round(100.0 * len(matched_pairs) / max(1, n_total), 2)
    recall_05 = round(100.0 * n_iou05 / max(1, n_total), 2)
    if not matched_pairs:
        return {"recall_at_05_pct": 0.0, "recall_at_03_pct": 0.0, "matched": 0, "total": n_total, "NME_io_pct": 99.9, "NME_box_pct": 99.9, "FR_008_pct": 100.0, "FR_010_pct": 100.0}

    # Check both direct order [0,1,2,3,4] and mirrored eye/mouth order [1,0,2,4,3] on first 30 matches
    perm_id = [0, 1, 2, 3, 4]
    perm_sw = [1, 0, 2, 4, 3]
    err_id = np.mean([np.linalg.norm(p[perm_id] - g, axis=1).mean() for p, g, _ in matched_pairs[:30]])
    err_sw = np.mean([np.linalg.norm(p[perm_sw] - g, axis=1).mean() for p, g, _ in matched_pairs[:30]])
    perm = perm_sw if err_sw < err_id else perm_id
    order_tag = "swapped_lr" if err_sw < err_id else "direct"

    nme_io_list: List[float] = []
    nme_box_list: List[float] = []
    for p, g, gb in matched_pairs:
        p_al = p[perm]
        dists = np.linalg.norm(p_al - g, axis=1)  # [5]
        mean_d = float(dists.mean())
        inter_oc = float(np.linalg.norm(g[0] - g[1]))
        box_diag = math.sqrt(max(1.0, (gb[2] - gb[0]) * (gb[3] - gb[1])))
        if inter_oc >= 2.0:
            nme_io_list.append(mean_d / inter_oc)
        nme_box_list.append(mean_d / box_diag)

    nme_io_arr = np.array(nme_io_list, dtype=np.float64)
    nme_box_arr = np.array(nme_box_list, dtype=np.float64)
    return {
        "recall_at_05_pct": recall_05,
        "recall_at_03_pct": recall_03,
        "matched": len(matched_pairs),
        "total": n_total,
        "landmark_order_resolved": order_tag,
        "NME_io_pct": round(float(nme_io_arr.mean() * 100.0), 2) if len(nme_io_arr) else 99.9,
        "NME_box_pct": round(float(nme_box_arr.mean() * 100.0), 2) if len(nme_box_arr) else 99.9,
        "FR_008_pct": round(float((nme_io_arr > 0.08).mean() * 100.0), 2) if len(nme_io_arr) else 100.0,
        "FR_010_pct": round(float((nme_io_arr > 0.10).mean() * 100.0), 2) if len(nme_io_arr) else 100.0,
    }


# ---------------------------------------------------------------------------
# Path C Runners: YuNet (MIT) & SCRFD-500M-KPS (ORT CUDA FP16 IOBinding)
# ---------------------------------------------------------------------------


class YuNetRunner:
    """OpenCV FaceDetectorYN wrapper for YuNet (MIT) supporting fixed or aspect-preserving sizes."""

    def __init__(self, onnx_path: Path, score_thr: float = 0.02, nms_thr: float = 0.30, top_k: int = 5000):
        self.onnx_path = str(onnx_path)
        self.score_thr = score_thr
        self.nms_thr = nms_thr
        self.top_k = top_k
        self.det = cv2.FaceDetectorYN.create(
            model=self.onnx_path,
            config="",
            input_size=(640, 640),
            score_threshold=score_thr,
            nms_threshold=nms_thr,
            top_k=top_k,
        )

    def predict(self, img_bgr: np.ndarray, mode: str = "640x640") -> Tuple[np.ndarray, np.ndarray]:
        oh, ow = img_bgr.shape[:2]
        if mode == "384x512":
            tw, th = 512, 384
            sc = min(tw / ow, th / oh)
            nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
            canvas = np.zeros((th, tw, 3), dtype=np.uint8)
            canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
            self.det.setInputSize((tw, th))
            _, faces = self.det.detect(canvas)
            sx, sy = sc, sc
        elif mode == "640x640":
            tw, th = 640, 640
            sc = min(tw / ow, th / oh)
            nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
            canvas = np.zeros((th, tw, 3), dtype=np.uint8)
            canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
            self.det.setInputSize((tw, th))
            _, faces = self.det.detect(canvas)
            sx, sy = sc, sc
        else:  # "aspect_640" (native aspect-preserving long side 640)
            sc = 640.0 / max(ow, oh)
            nw, nh = max(32, int(round(ow * sc))), max(32, int(round(oh * sc)))
            resized = cv2.resize(img_bgr, (nw, nh))
            self.det.setInputSize((nw, nh))
            _, faces = self.det.detect(resized)
            sx, sy = nw / ow, nh / oh

        if faces is None or len(faces) == 0:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        boxes = np.zeros((len(faces), 5), dtype=np.float32)
        boxes[:, 0] = faces[:, 0] / sx
        boxes[:, 1] = faces[:, 1] / sy
        boxes[:, 2] = (faces[:, 0] + faces[:, 2]) / sx
        boxes[:, 3] = (faces[:, 1] + faces[:, 3]) / sy
        boxes[:, 4] = faces[:, 14]

        kps = np.zeros((len(faces), 5, 2), dtype=np.float32)
        for k in range(5):
            kps[:, k, 0] = faces[:, 4 + 2 * k] / sx
            kps[:, k, 1] = faces[:, 5 + 2 * k] / sy
        return boxes, kps


class SCRFDRunner:
    """InsightFace SCRFD-500M-KPS ORT CUDA FP16 IOBinding runner (zero CPU fallback)."""

    def __init__(self, onnx_path: Path, use_fp16: bool = True, input_hw: Tuple[int, int] = (640, 640), device_id: int = 0):
        import onnx
        import onnxruntime as ort

        self.input_hw = input_hw
        self.device_id = device_id
        self.use_fp16 = use_fp16
        model_p = onnx_path
        if use_fp16:
            fp16_p = onnx_path.with_name(onnx_path.stem + "_fp16safe.onnx")
            if not fp16_p.exists():
                from onnxconverter_common import float16 as ort_fp16

                m = onnx.load(str(onnx_path))
                safe_block = [
                    "Resize", "ReduceMean", "ReduceSum", "ReduceL2", "Pow", "Sqrt",
                    "Div", "Softmax", "LayerNormalization", "InstanceNormalization",
                    "MeanVarianceNormalization", "Exp", "Sigmoid",
                ]
                m16 = ort_fp16.convert_float_to_float16(m, keep_io_types=True, op_block_list=safe_block)
                onnx.save(m16, str(fp16_p))
            model_p = fp16_p

        self.sess = ort.InferenceSession(str(model_p), providers=["CUDAExecutionProvider"])
        assert "CUDAExecutionProvider" in self.sess.get_providers(), f"SCRFD ORT not on CUDA: {self.sess.get_providers()}"
        self.in_name = self.sess.get_inputs()[0].name
        self.in_dtype = np.float16 if self.sess.get_inputs()[0].type == "tensor(float16)" else np.float32
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.fmc = 3
        self.strides = [8, 16, 32]
        self.num_anchors = 2
        self._centers: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _get_centers(self, fh: int, fw: int, stride: int) -> np.ndarray:
        key = (fh, fw, stride)
        if key not in self._centers:
            ys, xs = np.mgrid[:fh, :fw]
            ac = np.stack([xs, ys], axis=-1).astype(np.float32) * float(stride)
            ac = np.stack([ac] * self.num_anchors, axis=-2).reshape(-1, 2)
            self._centers[key] = ac
        return self._centers[key]

    def predict(self, img_bgr: np.ndarray, score_thr: float = 0.02, nms_iou: float = 0.40) -> Tuple[np.ndarray, np.ndarray]:
        th, tw = self.input_hw
        oh, ow = img_bgr.shape[:2]
        sc = min(tw / ow, th / oh)
        nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
        img_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((img_rgb - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]
        arr = np.ascontiguousarray(blob, dtype=self.in_dtype)

        t_in = torch.from_numpy(arr).to(f"cuda:{self.device_id}").contiguous()
        io_bind = self.sess.io_binding()
        io_bind.bind_input(self.in_name, "cuda", self.device_id, self.in_dtype, tuple(t_in.shape), t_in.data_ptr())
        for on in self.out_names:
            io_bind.bind_output(on, "cuda", self.device_id)
        self.sess.run_with_iobinding(io_bind)
        outs = [o.astype(np.float32) for o in io_bind.copy_outputs_to_cpu()]

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_kps: List[np.ndarray] = []
        fmc = self.fmc
        for idx, stride in enumerate(self.strides):
            scores = outs[idx].reshape(-1)
            bbox_p = outs[idx + fmc].reshape(-1, 4) * float(stride)
            kps_p = outs[idx + fmc * 2].reshape(-1, 10) * float(stride) if len(outs) >= 9 else None
            fh, fw = th // stride, tw // stride
            ac = self._get_centers(fh, fw, stride)
            pos = np.where(scores >= score_thr)[0]
            if len(pos) == 0:
                continue
            ac_p = ac[pos]
            bp = bbox_p[pos]
            bx = np.stack([ac_p[:, 0] - bp[:, 0], ac_p[:, 1] - bp[:, 1], ac_p[:, 0] + bp[:, 2], ac_p[:, 1] + bp[:, 3]], axis=-1)
            all_boxes.append(bx / sc)
            all_scores.append(scores[pos])
            if kps_p is not None:
                kp = kps_p[pos].reshape(-1, 5, 2)
                kp[:, :, 0] += ac_p[:, None, 0]
                kp[:, :, 1] += ac_p[:, None, 1]
                all_kps.append(kp / sc)
            else:
                all_kps.append(np.zeros((len(pos), 5, 2), dtype=np.float32))

        if not all_boxes:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        kps = np.concatenate(all_kps, axis=0)
        keep = _nms_np(boxes, scores, iou_thr=nms_iou)
        return np.concatenate([boxes[keep], scores[keep, None]], axis=1), kps[keep]


# ---------------------------------------------------------------------------
# Shared-Backbone Face + 5-Point Diagnostic Head (`LiteFPNFace5PtHead`)
# ---------------------------------------------------------------------------


class LiteFPNFace5PtHead(nn.Module):
    """
    Lightweight P2-P4 (`s4/s8/s16`, `96/192/384 -> 128`-ch) Anchor-Free Face + 5-pt Head
    mounted directly on `ConvNeXt-Tiny 5T` shared pyramid.
    """

    def __init__(self, in_channels: Tuple[int, int, int] = (96, 192, 384), feat_channels: int = 128):
        super().__init__()
        self.strides = (4, 8, 16)
        self.base_ranges = ((0.0, 24.0), (20.0, 72.0), (64.0, 1e8))
        gn = _gn_groups(feat_channels, 8)
        self.laterals = nn.ModuleList([nn.Conv2d(c, feat_channels, 1, bias=False) for c in in_channels])
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(feat_channels, feat_channels, 3, padding=1, bias=False), nn.GroupNorm(gn, feat_channels), nn.SiLU(inplace=True))
            for _ in in_channels
        ])
        self.tower = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, padding=1, bias=False),
            nn.GroupNorm(gn, feat_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels, 3, padding=1, bias=False),
            nn.GroupNorm(gn, feat_channels),
            nn.SiLU(inplace=True),
        )
        self.cls_pred = nn.Conv2d(feat_channels, 1, 3, padding=1)
        self.reg_pred = nn.Conv2d(feat_channels, 4, 3, padding=1)
        self.ctr_pred = nn.Conv2d(feat_channels, 1, 3, padding=1)
        self.kps_pred = nn.Conv2d(feat_channels, 10, 3, padding=1)
        self.scales = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in self.strides])
        nn.init.constant_(self.cls_pred.bias, -math.log((1.0 - 0.01) / 0.01))

    def forward(self, pyramid: Sequence[torch.Tensor]):
        f2, f3, f4 = pyramid[0], pyramid[1], pyramid[2]  # s4, s8, s16
        l4 = self.laterals[2](f4)
        l3 = self.laterals[1](f3) + F.interpolate(l4, size=f3.shape[-2:], mode="nearest")
        l2 = self.laterals[0](f2) + F.interpolate(l3, size=f2.shape[-2:], mode="nearest")
        feats = [self.fpn_convs[i](x) for i, x in enumerate((l2, l3, l4))]

        cls_o, reg_o, ctr_o, kps_o = [], [], [], []
        for i, feat in enumerate(feats):
            t = self.tower(feat)
            cls_o.append(self.cls_pred(t))
            reg_o.append(F.relu(self.reg_pred(t) * self.scales[i]))
            ctr_o.append(self.ctr_pred(t))
            kps_o.append(self.kps_pred(t))
        return cls_o, reg_o, ctr_o, kps_o

    def compute_loss(
        self,
        cls_o: Sequence[torch.Tensor],
        reg_o: Sequence[torch.Tensor],
        ctr_o: Sequence[torch.Tensor],
        kps_o: Sequence[torch.Tensor],
        targets: Sequence[Dict[str, Any]],
        hw: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        B = cls_o[0].shape[0]
        dev = cls_o[0].device
        scale_f = min(hw) / 384.0
        ranges = [(lo * scale_f, hi * scale_f if hi < 1e7 else hi) for lo, hi in self.base_ranges]

        pts_all, strides_all, lo_all, hi_all = [], [], [], []
        cls_flat, reg_flat, ctr_flat, kps_flat = [], [], [], []
        for lvl, stride in enumerate(self.strides):
            _, _, fh, fw = cls_o[lvl].shape
            ys = (torch.arange(fh, device=dev, dtype=torch.float32) + 0.5) * stride
            xs = (torch.arange(fw, device=dev, dtype=torch.float32) + 0.5) * stride
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
            pts_all.append(pts)
            strides_all.append(torch.full((pts.shape[0],), float(stride), device=dev))
            lo_all.append(torch.full((pts.shape[0],), ranges[lvl][0], device=dev))
            hi_all.append(torch.full((pts.shape[0],), ranges[lvl][1], device=dev))
            cls_flat.append(cls_o[lvl].flatten(2).transpose(1, 2))
            reg_flat.append(reg_o[lvl].flatten(2).transpose(1, 2))
            ctr_flat.append(ctr_o[lvl].flatten(2).transpose(1, 2))
            kps_flat.append(kps_o[lvl].flatten(2).transpose(1, 2))

        pts = torch.cat(pts_all, dim=0)
        st = torch.cat(strides_all, dim=0)
        r_lo = torch.cat(lo_all, dim=0)
        r_hi = torch.cat(hi_all, dim=0)
        cls_cat = torch.cat(cls_flat, dim=1).float()
        reg_cat = torch.cat(reg_flat, dim=1).float()
        ctr_cat = torch.cat(ctr_flat, dim=1).float()
        kps_cat = torch.cat(kps_flat, dim=1).float()

        loss_cls_sum = cls_cat.sum() * 0.0
        loss_box_sum = cls_cat.sum() * 0.0
        loss_ctr_sum = cls_cat.sum() * 0.0
        loss_kps_sum = cls_cat.sum() * 0.0
        n_pos_tot = 0
        n_kps_pos = 0

        for b in range(B):
            gt_b = targets[b]["boxes"].to(dev)
            has_kps = bool(targets[b]["has_kps"])
            gt_k = targets[b]["kps"].to(dev) if has_kps else None

            cls_tgt = torch.zeros((pts.shape[0], 1), device=dev)
            if gt_b.shape[0] > 0:
                px, py = pts[:, 0:1], pts[:, 1:2]
                l = px - gt_b[:, 0][None, :]
                t = py - gt_b[:, 1][None, :]
                r = gt_b[:, 2][None, :] - px
                bt = gt_b[:, 3][None, :] - py
                ltrb = torch.stack([l, t, r, bt], dim=-1)  # [L, M, 4]
                inside = ltrb.min(dim=-1).values > 0.0

                cx = 0.5 * (gt_b[:, 0] + gt_b[:, 2])[None, :]
                cy = 0.5 * (gt_b[:, 1] + gt_b[:, 3])[None, :]
                rad = 1.5 * st[:, None]
                in_ctr = ((px - cx).abs() <= rad) & ((py - cy).abs() <= rad)
                max_d = ltrb.max(dim=-1).values
                in_rng = (max_d >= r_lo[:, None]) & (max_d <= r_hi[:, None])
                valid = inside & in_ctr & in_rng

                areas = (gt_b[:, 2] - gt_b[:, 0]).clamp(min=1.0) * (gt_b[:, 3] - gt_b[:, 1]).clamp(min=1.0)
                cost = areas[None, :].expand(pts.shape[0], -1).clone()
                cost[~valid] = 1e12
                min_area, matched = cost.min(dim=1)
                pos_mask = min_area < 1e11

                if pos_mask.any():
                    cls_tgt[pos_mask, 0] = 1.0
                    p_idx = torch.where(pos_mask)[0]
                    m_gt = matched[p_idx]
                    n_pos_tot += int(p_idx.numel())

                    pred_ltrb = reg_cat[b, p_idx] * st[p_idx, None]
                    p_pts = pts[p_idx]
                    pred_boxes = torch.stack([
                        p_pts[:, 0] - pred_ltrb[:, 0],
                        p_pts[:, 1] - pred_ltrb[:, 1],
                        p_pts[:, 0] + pred_ltrb[:, 2],
                        p_pts[:, 1] + pred_ltrb[:, 3],
                    ], dim=-1)
                    tgt_boxes = gt_b[m_gt]
                    loss_box_sum = loss_box_sum + generalized_box_iou_loss(pred_boxes, tgt_boxes, reduction="sum")

                    tgt_ltrb = ltrb[p_idx, m_gt]
                    lr_min = torch.minimum(tgt_ltrb[:, 0], tgt_ltrb[:, 2])
                    lr_max = torch.maximum(tgt_ltrb[:, 0], tgt_ltrb[:, 2]).clamp(min=1e-4)
                    tb_min = torch.minimum(tgt_ltrb[:, 1], tgt_ltrb[:, 3])
                    tb_max = torch.maximum(tgt_ltrb[:, 1], tgt_ltrb[:, 3]).clamp(min=1e-4)
                    ctr_tgt = torch.sqrt((lr_min / lr_max) * (tb_min / tb_max)).clamp(0.0, 1.0)
                    loss_ctr_sum = loss_ctr_sum + F.binary_cross_entropy_with_logits(ctr_cat[b, p_idx, 0], ctr_tgt, reduction="sum")

                    if has_kps and gt_k is not None:
                        tgt_k = gt_k[m_gt]  # [P, 5, 2]
                        tgt_k_off = (tgt_k - p_pts[:, None, :]) / st[p_idx, None, None]
                        pred_k_off = kps_cat[b, p_idx].reshape(-1, 5, 2)
                        loss_kps_sum = loss_kps_sum + F.smooth_l1_loss(pred_k_off, tgt_k_off, beta=0.5, reduction="sum") / 10.0
                        n_kps_pos += int(p_idx.numel())

            loss_cls_sum = loss_cls_sum + sigmoid_focal_loss(cls_cat[b], cls_tgt, alpha=0.25, gamma=2.0, reduction="sum")

        denom = float(max(1, n_pos_tot))
        l_cls = loss_cls_sum / denom
        l_box = loss_box_sum / denom
        l_ctr = loss_ctr_sum / denom
        l_kps = (loss_kps_sum / float(max(1, n_kps_pos))) if n_kps_pos > 0 else (kps_cat.sum() * 0.0)
        return {"loss_total": l_cls + l_box + l_ctr + 0.5 * l_kps, "loss_cls": l_cls, "loss_box": l_box, "loss_kps": l_kps}

    @torch.no_grad()
    def decode(
        self,
        cls_o: Sequence[torch.Tensor],
        reg_o: Sequence[torch.Tensor],
        ctr_o: Sequence[torch.Tensor],
        kps_o: Sequence[torch.Tensor],
        hw: Tuple[int, int],
        score_thresh: float = 0.03,
        nms_iou: float = 0.40,
        max_dets: int = 300,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        H, W = hw
        B = cls_o[0].shape[0]
        dev = cls_o[0].device
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        for b in range(B):
            b_boxes, b_scores, b_kps = [], [], []
            for lvl, stride in enumerate(self.strides):
                _, _, fh, fw = cls_o[lvl].shape
                sc = torch.sqrt(cls_o[lvl][b, 0].float().sigmoid() * ctr_o[lvl][b, 0].float().sigmoid()).reshape(-1)
                keep = sc >= score_thresh
                if not keep.any():
                    continue
                idx = torch.where(keep)[0]
                if idx.numel() > 1000:
                    topv, topi = torch.topk(sc[idx], 1000)
                    idx = idx[topi]
                    sc_k = topv
                else:
                    sc_k = sc[idx]
                ys = (idx // fw).float() + 0.5
                xs = (idx % fw).float() + 0.5
                px = xs * stride
                py = ys * stride
                reg_k = reg_o[lvl][b].float().flatten(1)[:, idx].T * stride
                bx = torch.stack([
                    (px - reg_k[:, 0]).clamp(0.0, float(W)),
                    (py - reg_k[:, 1]).clamp(0.0, float(H)),
                    (px + reg_k[:, 2]).clamp(0.0, float(W)),
                    (py + reg_k[:, 3]).clamp(0.0, float(H)),
                ], dim=-1)
                kp_k = kps_o[lvl][b].float().flatten(1)[:, idx].T.reshape(-1, 5, 2) * stride
                kp_k[:, :, 0] += px[:, None]
                kp_k[:, :, 1] += py[:, None]
                b_boxes.append(bx)
                b_scores.append(sc_k)
                b_kps.append(kp_k)

            if not b_boxes:
                out.append((np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)))
                continue
            bx_all = torch.cat(b_boxes, dim=0)
            sc_all = torch.cat(b_scores, dim=0)
            kp_all = torch.cat(b_kps, dim=0)
            keep_nms = batched_nms(bx_all, sc_all, torch.zeros_like(sc_all, dtype=torch.long), nms_iou)[:max_dets]
            bx_np = bx_all[keep_nms].cpu().numpy()
            sc_np = sc_all[keep_nms].cpu().numpy()
            kp_np = kp_all[keep_nms].cpu().numpy()
            out.append((np.concatenate([bx_np, sc_np[:, None]], axis=1), kp_np))
        return out


class JointFace5PtDataset(Dataset):
    """Joint WIDER FACE train (boxes) + CelebA train (boxes + 5-pt landmarks) dataset."""

    def __init__(
        self,
        wider_records: List[Dict[str, Any]],
        wider_img_dir: Path,
        celeba_records: List[Dict[str, Any]],
        hw: Tuple[int, int] = (384, 512),
        is_train: bool = True,
    ):
        self.hw = hw
        self.is_train = is_train
        self.samples: List[Dict[str, Any]] = []
        for rec in wider_records:
            valid_b = [b for b, inv in zip(rec["boxes"], rec["invalid"]) if inv == 0]
            if valid_b:
                self.samples.append({
                    "path": str(wider_img_dir / rec["rel_path"]),
                    "boxes": valid_b,
                    "kps": None,
                    "has_kps": False,
                })
        for rec in celeba_records:
            self.samples.append({
                "path": rec["path"],
                "boxes": [rec["box_xyxy"]],
                "kps": [rec["kps_5pt"]],
                "has_kps": True,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        rec = self.samples[idx]
        H, W = self.hw
        with Image.open(rec["path"]) as raw:
            im = raw.convert("RGB")
            if self.is_train and random.random() < 0.5:
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.85, 1.15))
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.85, 1.15))
            ow, oh = im.size
            base_s = min(W / ow, H / oh)
            s_jit = random.uniform(0.85, 1.15) if (self.is_train and random.random() < 0.5) else 1.0
            sc = base_s * s_jit
            nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
            arr_r = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.uint8)

        canvas = np.full((H, W, 3), 114, dtype=np.uint8)
        cw, ch = min(W, nw), min(H, nh)
        canvas[:ch, :cw] = arr_r[:ch, :cw]

        boxes: List[List[float]] = []
        kps_list: List[List[List[float]]] = []
        for bi, b in enumerate(rec["boxes"]):
            x1 = max(0.0, min(float(W), b[0] * sc))
            y1 = max(0.0, min(float(H), b[1] * sc))
            x2 = max(0.0, min(float(W), b[2] * sc))
            y2 = max(0.0, min(float(H), b[3] * sc))
            if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
                boxes.append([x1, y1, x2, y2])
                if rec["has_kps"]:
                    kp = [[p[0] * sc, p[1] * sc] for p in rec["kps"][bi]]
                    kps_list.append(kp)

        if self.is_train and random.random() < 0.5 and boxes:
            canvas = canvas[:, ::-1].copy()
            for b in boxes:
                ox1, ox2 = b[0], b[2]
                b[0], b[2] = float(W) - ox2, float(W) - ox1
            if rec["has_kps"]:
                for kp in kps_list:
                    for p in kp:
                        p[0] = float(W) - p[0]
                    # Swap left/right eyes (0,1) and mouth corners (3,4) on horizontal flip!
                    kp[0], kp[1] = kp[1], kp[0]
                    kp[3], kp[4] = kp[4], kp[3]

        img_t = torch.from_numpy(canvas).permute(2, 0, 1).float().mul_(1.0 / 255.0)
        return img_t, {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "kps": torch.tensor(kps_list, dtype=torch.float32) if kps_list else torch.zeros((0, 5, 2), dtype=torch.float32),
            "has_kps": bool(rec["has_kps"] and len(kps_list) == len(boxes) and len(boxes) > 0),
        }


def collate_face(batch):
    return torch.stack([b[0] for b in batch], dim=0), [b[1] for b in batch]


@torch.no_grad()
def evaluate_shared_face_head(
    backbone: RADIOHybridStudent,
    face_head: LiteFPNFace5PtHead,
    wider_val_recs: List[Dict[str, Any]],
    wider_val_imgs: Path,
    wider_gt_dir: Path,
    celeba_test_recs: List[Dict[str, Any]],
    hw: Tuple[int, int],
    batch_size: int = 32,
    device: str = "cuda",
) -> Dict[str, Any]:
    backbone.eval()
    face_head.eval()
    H, W = hw
    t0 = time.time()

    def _infer_paths(paths: List[Path]) -> List[Tuple[np.ndarray, np.ndarray]]:
        preds: List[Tuple[np.ndarray, np.ndarray]] = []
        for s in range(0, len(paths), batch_size):
            chunk = paths[s : s + batch_size]
            tensors: List[torch.Tensor] = []
            scales: List[float] = []
            for p in chunk:
                with Image.open(p) as raw:
                    im = raw.convert("RGB")
                    ow, oh = im.size
                    sc = min(W / ow, H / oh)
                    nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
                    canvas = np.full((H, W, 3), 114, dtype=np.uint8)
                    canvas[:nh, :nw] = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
                tensors.append(torch.from_numpy(canvas).permute(2, 0, 1).float().mul_(1.0 / 255.0))
                scales.append(sc)
            x = torch.stack(tensors, dim=0).to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                pyr = backbone.forward_backbone(x, return_pyramid=True, only_pyramid=True)["pyramid"]
                cls_o, reg_o, ctr_o, kps_o = face_head(pyr)
            decs = face_head.decode(cls_o, reg_o, ctr_o, kps_o, hw)
            for (bx, kp), sc in zip(decs, scales):
                if len(bx) > 0:
                    bx = bx.copy()
                    bx[:, :4] /= sc
                    kp = kp / sc
                preds.append((bx, kp))
        return preds

    wf_paths = [wider_val_imgs / r["rel_path"] for r in wider_val_recs]
    wf_preds_list = _infer_paths(wf_paths)
    preds_by_rel = {r["rel_path"]: p[0] for r, p in zip(wider_val_recs, wf_preds_list)}
    wider_m = evaluate_wider_face_official(preds_by_rel, wider_gt_dir)

    cb_paths = [Path(r["path"]) for r in celeba_test_recs]
    cb_preds = _infer_paths(cb_paths)
    celeba_m = compute_5pt_nme(cb_preds, celeba_test_recs)

    return {
        "hw": list(hw),
        "wider_face_val": wider_m,
        "celeba_5pt_test": celeba_m,
        "eval_sec": round(time.time() - t0, 1),
    }


def _load_d3_4in1(ckpt_path: Path, device: str) -> Shared4In1Model:
    assert ckpt_path.exists(), f"Missing D3_joint_shared checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb = RADIOHybridStudent(arch=CONVNEXT_ARCH, pretrained=False, drop_path_rate=0.0).to(device)
    mtl = NativePyramidMTLModel(backbone=bb, mid_dim=128, normal_mid_dim=96, use_edge_refine=True).to(device)
    m = Shared4In1Model(mtl_model=mtl, num_classes=80, det_channels=128, det_convs=2).to(device)
    m.load_state_dict(_strip_compile_prefix(ck["model_state_dict"]), strict=True)
    m.eval()
    return m


def _prepare_coco_val_only(coco_root: Path, drive_cache_dir: Optional[Path]) -> Tuple[Dict[str, Any], Any]:
    """Download ONLY val2017 (800 MB) + annotations (250 MB) for post-FT 4-task forgetting audit (skips 19GB train2017!)."""
    coco_root.mkdir(parents=True, exist_ok=True)
    ann_dir = coco_root / "annotations"
    if not (ann_dir / "instances_val2017.json").exists():
        z_ann = coco_root / "annotations_trainval2017.zip"
        fast_download_file(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            z_ann,
            num_workers=16,
            drive_cache_dir=drive_cache_dir,
            min_expected_bytes=200_000_000,
        )
        _fast_unzip(z_ann, coco_root)
        z_ann.unlink(missing_ok=True)
    val_dir = coco_root / "val2017"
    if not val_dir.exists() or len(list(val_dir.glob("*.jpg"))) < 4990:
        z_val = coco_root / "val2017.zip"
        fast_download_file(
            "http://images.cocodataset.org/zips/val2017.zip",
            z_val,
            num_workers=16,
            drive_cache_dir=drive_cache_dir,
            min_expected_bytes=750_000_000,
        )
        _fast_unzip(z_val, coco_root)
        z_val.unlink(missing_ok=True)
    from pycocotools.coco import COCO

    det_val_json = json.loads((ann_dir / "instances_val2017.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_dir / "instances_val2017.json"))
    return det_val_json, coco_gt


def train_shared_face_arm(
    arm: str,
    hw: Tuple[int, int],
    freeze_bb: bool,
    d3_ckpt_path: Path,
    wider_paths: Dict[str, Path],
    wider_train_recs: List[Dict[str, Any]],
    wider_val_recs: List[Dict[str, Any]],
    celeba_meta: Dict[str, Any],
    out_root: Path,
    drive_root: Path,
    coco_root: Path,
    epochs: int = 30,
    workers: int = 6,
    seed: int = 42,
    resume: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    seed_everything(seed)
    t_arm = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if hw == (480, 640):
        bs = 32 if freeze_bb else 16
    elif vram_gb >= 35.0:
        bs = 64 if freeze_bb else 48
    else:
        bs = 48 if freeze_bb else 24

    lr_head = 1.2e-3 * math.sqrt(bs / 32.0)
    lr_bb = 0.0 if freeze_bb else (5.0e-5 * math.sqrt(bs / 32.0))

    arm_dir = out_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    drive_arm = (drive_root / "v2_step2" / "face" / arm) if drive_root.exists() else None
    ckpt_latest_local = arm_dir / "latest_ckpt.pt"
    ckpt_last_local = arm_dir / "last.pt"
    summary_path = arm_dir / "summary.json"

    print(f"\n================ Shared Face Arm: {arm} (hw={hw}, freeze_bb={freeze_bb}, B={bs}, ep={epochs}) ================", flush=True)
    model_4in1 = _load_d3_4in1(d3_ckpt_path, device=device)
    backbone = model_4in1.mtl.backbone
    face_head = LiteFPNFace5PtHead().to(device)

    # Exact 2xMACs FLOPs of LiteFPNFace5PtHead
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad():
        dummy = torch.randn(1, 3, hw[0], hw[1], device=device)
        pyr_d = backbone.forward_backbone(dummy, return_pyramid=True, only_pyramid=True)["pyramid"]
        with FlopCounterMode(display=False) as fc:
            _ = face_head(pyr_d)
        head_gflops = round(fc.get_total_flops() / 1e9, 3)
    head_params_m = round(sum(p.numel() for p in face_head.parameters()) / 1e6, 3)

    for p in model_4in1.parameters():
        p.requires_grad = False
    if not freeze_bb:
        for p in backbone.parameters():
            p.requires_grad = True
    for p in face_head.parameters():
        p.requires_grad = True

    train_ds = JointFace5PtDataset(wider_train_recs, wider_paths["train_imgs"], celeba_meta["train"], hw=hw, is_train=True)
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True, collate_fn=collate_face, persistent_workers=(workers > 0)
    )

    steps_per_ep = len(train_loader)
    total_steps = steps_per_ep * epochs
    head_warmup = min(400, max(1, steps_per_ep // 2))
    bb_hold = 500 if not freeze_bb else 0

    pgroups: List[Dict[str, Any]] = [{"params": list(face_head.parameters()), "lr": lr_head, "weight_decay": 1e-4}]
    lambdas = [
        lambda s: (s + 1) / head_warmup
        if s < head_warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - head_warmup) / max(1, total_steps - head_warmup)))
    ]
    if not freeze_bb:
        pgroups.append({"params": [p for p in backbone.parameters() if p.requires_grad], "lr": lr_bb, "weight_decay": 1e-4})
        lambdas.append(
            lambda s: 0.0
            if s < bb_hold
            else (
                (s - bb_hold + 1) / head_warmup
                if s < bb_hold + head_warmup
                else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - bb_hold - head_warmup) / max(1, total_steps - bb_hold - head_warmup)))
            )
        )

    try:
        opt = torch.optim.AdamW(pgroups, fused=True)
    except Exception:
        opt = torch.optim.AdamW(pgroups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambdas)

    start_ep = 1
    history: List[Dict[str, Any]] = []
    if resume:
        if not ckpt_latest_local.exists() and drive_arm is not None and (drive_arm / "latest_ckpt.pt").exists():
            shutil.copyfile(drive_arm / "latest_ckpt.pt", ckpt_latest_local)
        if ckpt_latest_local.exists():
            ck = torch.load(ckpt_latest_local, map_location="cpu", weights_only=False)
            face_head.load_state_dict(ck["face_head_state_dict"], strict=True)
            if not freeze_bb and ck.get("backbone_state_dict") is not None:
                backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
            opt.load_state_dict(ck["optimizer_state_dict"])
            sched.load_state_dict(ck["scheduler_state_dict"])
            start_ep = int(ck["epoch"]) + 1
            history = list(ck.get("history", []))
            print(f"  [Resume] Restored {arm} from epoch {start_ep - 1}", flush=True)

    for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        face_head.train()
        backbone.eval() if freeze_bb else backbone.train()
        torch.cuda.reset_peak_memory_stats()

        s_tot, s_cls, s_box, s_kps, n_st = 0.0, 0.0, 0.0, 0.0, 0
        for step, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                if freeze_bb:
                    with torch.no_grad():
                        pyr = backbone.forward_backbone(imgs, return_pyramid=True, only_pyramid=True)["pyramid"]
                else:
                    pyr = backbone.forward_backbone(imgs, return_pyramid=True, only_pyramid=True)["pyramid"]
                cls_o, reg_o, ctr_o, kps_o = face_head(pyr)
                losses = face_head.compute_loss(cls_o, reg_o, ctr_o, kps_o, targets, hw)
            losses["loss_total"].backward()
            torch.nn.utils.clip_grad_norm_(
                list(face_head.parameters()) + ([] if freeze_bb else [p for p in backbone.parameters() if p.requires_grad]),
                max_norm=5.0,
            )
            opt.step()
            sched.step()
            s_tot += float(losses["loss_total"].item())
            s_cls += float(losses["loss_cls"].item())
            s_box += float(losses["loss_box"].item())
            s_kps += float(losses["loss_kps"].item())
            n_st += 1

        ep_sec = time.time() - t_ep
        ep_rec = {
            "epoch": ep,
            "train_loss": round(s_tot / max(1, n_st), 4),
            "train_cls": round(s_cls / max(1, n_st), 4),
            "train_box": round(s_box / max(1, n_st), 4),
            "train_kps": round(s_kps / max(1, n_st), 4),
            "epoch_sec": round(ep_sec, 1),
            "img_per_sec": round((n_st * bs) / max(0.1, ep_sec), 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        if ep in (1, 10, 20, epochs):
            print(
                f"  [{arm} ep {ep:02d}/{epochs}] loss={ep_rec['train_loss']:.4f} "
                f"(cls={ep_rec['train_cls']:.3f} box={ep_rec['train_box']:.3f} kps={ep_rec['train_kps']:.3f}) "
                f"{ep_rec['img_per_sec']:.1f} img/s vram={ep_rec['peak_vram_gb']:.2f}G",
                flush=True,
            )
        history.append(ep_rec)
        torch.save(
            {
                "arm": arm,
                "epoch": ep,
                "face_head_state_dict": face_head.state_dict(),
                "backbone_state_dict": backbone.state_dict() if not freeze_bb else None,
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "history": history,
            },
            ckpt_latest_local,
        )
        _mirror_to_drive(ckpt_latest_local, drive_arm)
        _atomic_write_json(summary_path, {"arm": arm, "status": f"running_ep_{ep}", "history": history})
        _mirror_to_drive(summary_path, drive_arm)

    eval_res = evaluate_shared_face_head(
        backbone, face_head, wider_val_recs, wider_paths["val_imgs"], wider_paths["gt_dir"], celeba_meta["test"], hw=hw, device=device
    )
    print(f"  >>> [{arm}] OFFICIAL WIDER val: {eval_res['wider_face_val']} | CelebA-5pt: {eval_res['celeba_5pt_test']}", flush=True)

    # For unfrozen arm, measure exact 4-task forgetting on COCO val2017 Det & NYUv2 test @ 384x512!
    forgetting_audit: Optional[Dict[str, Any]] = None
    if not freeze_bb:
        print(f"  [{arm}] Running post-face-FT 4-task forgetting audit (COCO val2017 Det + NYUv2 test @ 384x512)...", flush=True)
        drive_coco_cache = (drive_root / "coco2017_zips") if drive_root.exists() else None
        det_val_json, coco_gt_det = _prepare_coco_val_only(coco_root, drive_coco_cache)
        val_det_ids = sorted(im["id"] for im in det_val_json["images"])
        val_det_ds = COCODetDataset(coco_root / "val2017", det_val_json, val_det_ids, (384, 512), is_train=False)
        val_det_loader = DataLoader(val_det_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_det)
        det_after = evaluate_coco_split(model_4in1, val_det_loader, coco_gt_det, val_det_ids, val_det_ds.contig_to_cat_id, (384, 512), device=device)

        from datasets import load_dataset

        nyu = load_dataset("tanganke/nyuv2")
        test_key = "val" if "val" in nyu else "test"
        nyu_te_bank = GPUNYUv2Bank(NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=(384, 512)).samples, device=device)
        model_4in1.eval()
        tracker = NYUv2MetricTracker(num_classes=13)
        with torch.no_grad():
            for st in range(0, nyu_te_bank.n, 16):
                idx_t = torch.arange(st, min(st + 16, nyu_te_bank.n), device=device)
                b = nyu_te_bank.sample_batch(idx_t, augment=False)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    p_seg, p_dep, p_nrm = model_4in1.mtl(b["image"])
                tracker.update_seg(p_seg, b["seg"])
                tracker.update_depth(p_dep, b["depth"])
                tracker.update_normal(p_nrm, b["normal"])
        nyu_after = tracker.compute()
        forgetting_audit = {
            "coco_val2017_det_after_face_ft": det_after,
            "nyuv2_test_384x512_after_face_ft": nyu_after,
        }
        print(f"  >>> [{arm}] AFTER FACE-FT DET: AP={det_after['AP']} person_AP={det_after['person_AP']}", flush=True)
        print(f"  >>> [{arm}] AFTER FACE-FT NYU: {nyu_after}", flush=True)

    final_summary = {
        "arm": arm,
        "status": "completed",
        "diagnostic_note": "30-ep shared-backbone resolution & representation decay diagnostic (not cross-schedule apples-to-apples vs 640-ep industrial models)",
        "hw": list(hw),
        "freeze_bb": freeze_bb,
        "epochs": epochs,
        "batch_size": bs,
        "face_head_params_M": head_params_m,
        "face_head_gflops_2xmacs": head_gflops,
        "official_eval": eval_res,
        "forgetting_audit_4task": forgetting_audit,
        "history": history,
        "total_elapsed_sec": round(time.time() - t_arm, 1),
    }

    torch.save(
        {
            "arm": arm,
            "hw": list(hw),
            "freeze_bb": freeze_bb,
            "face_head_state_dict": face_head.state_dict(),
            "backbone_state_dict": backbone.state_dict() if not freeze_bb else None,
            "official_eval": eval_res,
        },
        ckpt_last_local,
    )
    _atomic_write_json(summary_path, final_summary)
    _mirror_to_drive(ckpt_last_local, drive_arm)
    _mirror_to_drive(summary_path, drive_arm)
    ckpt_latest_local.unlink(missing_ok=True)
    del model_4in1, face_head, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return final_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Step 2 (V2-B): Face Detection + 5-pt Landmarks Evaluation & Diagnostic")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "eval_bypass", "train_shared"])
    parser.add_argument("--arms", type=str, default="F_shared_frozen_384,F_shared_ft_384,F_shared_frozen_480")
    parser.add_argument("--out-dir", type=str, default="/content/v2_step2_face_out")
    parser.add_argument("--work-dir", type=str, default="/content/v2_step2_face_work")
    parser.add_argument("--coco-root", type=str, default="/content/coco2017")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/multi_teacher_distill")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    out_root = Path(args.out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path(args.drive_root).expanduser()
    drive_step2 = drive_root / "v2_step2" / "face" if drive_root.exists() else None
    master_path = out_root / "step2_face_master_summary.json"

    print("=== v2 Step 2 (V2-B): Face Detection + 5-Point Landmarks Evaluation & Diagnostic ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB)", flush=True)

    need_train = args.mode in ("all", "train_shared")
    wider_paths = prepare_wider_face(work_dir, need_train=need_train)
    wider_val_recs = parse_wider_bbx_txt(wider_paths["split_dir"] / "wider_face_val_bbx_gt.txt")
    wider_train_recs = parse_wider_bbx_txt(wider_paths["split_dir"] / "wider_face_train_bbx_gt.txt") if need_train else []
    celeba_meta = prepare_celeba_5pt(work_dir, n_train=4000 if need_train else 0, n_test=2000)

    master: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "datasets": {
            "wider_face_val_imgs": len(wider_val_recs),
            "wider_face_train_imgs": len(wider_train_recs),
            "celeba_5pt_test_imgs": len(celeba_meta["test"]),
            "celeba_5pt_train_imgs": len(celeba_meta["train"]),
        },
        "path_c_bypass": {},
        "f_shared_diagnostic": {},
    }
    if not args.no_resume and master_path.exists():
        master = json.loads(master_path.read_text())

    # 1. Path C Ultra-Light Bypass Evaluation (YuNet MIT & SCRFD-500M-KPS non-commercial ref)
    if args.mode in ("all", "eval_bypass"):
        models_dir = work_dir / "tier2_models"
        models_dir.mkdir(parents=True, exist_ok=True)

        # (a) YuNet (MIT) across 384x512, 640x640, and native aspect_640
        yunet_onnx = _download_urls(FACE_ASSETS["yunet"]["urls"], models_dir / FACE_ASSETS["yunet"]["filename"])
        yunet = YuNetRunner(yunet_onnx, score_thr=0.02, nms_thr=0.30, top_k=5000)
        for mode_tag in ("384x512", "640x640", "aspect_640"):
            rk = f"yunet_{mode_tag}"
            if rk in master["path_c_bypass"] and not args.no_resume:
                print(f"  [Skip] {rk} already evaluated.", flush=True)
                continue
            print(f"\n=== [Path C Face] Evaluating YuNet ({mode_tag}, MIT) ===", flush=True)
            t0 = time.time()
            preds_wf: Dict[str, np.ndarray] = {}
            for rec in wider_val_recs:
                im_bgr = cv2.imread(str(wider_paths["val_imgs"] / rec["rel_path"]))
                if im_bgr is None:
                    continue
                bx, _ = yunet.predict(im_bgr, mode=mode_tag)
                preds_wf[rec["rel_path"]] = bx
            wf_m = evaluate_wider_face_official(preds_wf, wider_paths["gt_dir"])

            preds_cb: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
            for rec in celeba_meta["test"]:
                im_bgr = cv2.imread(rec["path"])
                preds_cb.append(yunet.predict(im_bgr, mode=mode_tag) if im_bgr is not None else None)
            cb_m = compute_5pt_nme(preds_cb, celeba_meta["test"])
            master["path_c_bypass"][rk] = {
                "license": FACE_ASSETS["yunet"]["license"],
                "mode": mode_tag,
                "wider_face_val": wf_m,
                "celeba_5pt_test": cb_m,
                "eval_sec": round(time.time() - t0, 1),
            }
            print(f"    [{rk}] WIDER={wf_m} | CelebA-5pt={cb_m}", flush=True)
            _atomic_write_json(master_path, master)
            _mirror_to_drive(master_path, drive_step2)

        # (b) SCRFD-500M-KPS (Non-commercial ref, ORT CUDA FP16 IOBinding) at 640x640 & 384x512
        scrfd_zip = _download_urls(FACE_ASSETS["scrfd_500m"]["urls"], models_dir / FACE_ASSETS["scrfd_500m"]["filename"])
        scrfd_onnx = _extract_onnx(scrfd_zip, FACE_ASSETS["scrfd_500m"]["inner_onnx"], models_dir)
        for hw_tag, hw_val in (("640x640", (640, 640)), ("384x512", (384, 512))):
            rk = f"scrfd_500m_{hw_tag}"
            if rk in master["path_c_bypass"] and not args.no_resume:
                print(f"  [Skip] {rk} already evaluated.", flush=True)
                continue
            print(f"\n=== [Path C Face] Evaluating SCRFD-500M-KPS ({hw_tag}, ORT CUDA FP16, non-commercial ref) ===", flush=True)
            t0 = time.time()
            runner_16 = SCRFDRunner(scrfd_onnx, use_fp16=True, input_hw=hw_val)
            runner_32 = SCRFDRunner(scrfd_onnx, use_fp16=False, input_hw=hw_val)
            sub_recs = celeba_meta["test"][:100]
            p16 = [runner_16.predict(cv2.imread(r["path"]), score_thr=0.02, nms_iou=0.40) for r in sub_recs]
            p32 = [runner_32.predict(cv2.imread(r["path"]), score_thr=0.02, nms_iou=0.40) for r in sub_recs]
            m16_s = compute_5pt_nme(p16, sub_recs)
            m32_s = compute_5pt_nme(p32, sub_recs)
            use_fp32_fb = (abs(m16_s["recall_at_05_pct"] - m32_s["recall_at_05_pct"]) > 1.0) or (abs(m16_s["NME_io_pct"] - m32_s["NME_io_pct"]) > 0.25)
            runner = runner_32 if use_fp32_fb else runner_16
            eval_prec = "fp32_cuda_fallback" if use_fp32_fb else "fp16_cuda"
            print(
                f"    [{rk} FP16 Parity CelebA-100] FP32(Rec05={m32_s['recall_at_05_pct']}, NME_io={m32_s['NME_io_pct']}%) vs "
                f"FP16(Rec05={m16_s['recall_at_05_pct']}, NME_io={m16_s['NME_io_pct']}%) -> active={eval_prec}",
                flush=True,
            )
            if use_fp32_fb:
                del runner_16
            else:
                del runner_32

            preds_wf = {}
            for rec in wider_val_recs:
                im_bgr = cv2.imread(str(wider_paths["val_imgs"] / rec["rel_path"]))
                if im_bgr is None:
                    continue
                bx, _ = runner.predict(im_bgr, score_thr=0.02, nms_iou=0.40)
                preds_wf[rec["rel_path"]] = bx
            wf_m = evaluate_wider_face_official(preds_wf, wider_paths["gt_dir"])

            preds_cb = []
            for rec in celeba_meta["test"]:
                im_bgr = cv2.imread(rec["path"])
                preds_cb.append(runner.predict(im_bgr, score_thr=0.02, nms_iou=0.40) if im_bgr is not None else None)
            cb_m = compute_5pt_nme(preds_cb, celeba_meta["test"])
            master["path_c_bypass"][rk] = {
                "license": FACE_ASSETS["scrfd_500m"]["license"],
                "hw": list(hw_val),
                "eval_precision": eval_prec,
                "fp16_parity_celeba100": {"fp32": m32_s, "fp16": m16_s},
                "wider_face_val": wf_m,
                "celeba_5pt_test": cb_m,
                "eval_sec": round(time.time() - t0, 1),
            }
            print(f"    [{rk}] WIDER={wf_m} | CelebA-5pt={cb_m}", flush=True)
            _atomic_write_json(master_path, master)
            _mirror_to_drive(master_path, drive_step2)
            del runner
            gc.collect()

    # 2. Shared-Backbone Diagnostic F_shared_head (30 ep)
    if args.mode in ("all", "train_shared"):
        d3_ckpt = drive_root / "v2_step1" / "D3_joint_shared" / "last.pt"
        arm_cfg_map = {
            "F_shared_frozen_384": ((384, 512), True),
            "F_shared_ft_384": ((384, 512), False),
            "F_shared_frozen_480": ((480, 640), True),
        }
        arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
        for arm in arm_list:
            if arm in master["f_shared_diagnostic"] and master["f_shared_diagnostic"][arm].get("status") == "completed" and not args.no_resume:
                print(f"  [Skip] {arm} already completed.", flush=True)
                continue
            hw_a, frz_a = arm_cfg_map[arm]
            arm_res = train_shared_face_arm(
                arm=arm,
                hw=hw_a,
                freeze_bb=frz_a,
                d3_ckpt_path=d3_ckpt,
                wider_paths=wider_paths,
                wider_train_recs=wider_train_recs,
                wider_val_recs=wider_val_recs,
                celeba_meta=celeba_meta,
                out_root=out_root,
                drive_root=drive_root,
                coco_root=Path(args.coco_root).expanduser(),
                epochs=args.epochs,
                workers=args.workers,
                seed=args.seed,
                resume=not args.no_resume,
                device=device,
            )
            master["f_shared_diagnostic"][arm] = arm_res
            master["total_elapsed_sec"] = round(time.time() - t_all, 1)
            _atomic_write_json(master_path, master)
            _mirror_to_drive(master_path, drive_step2)

    master["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _atomic_write_json(master_path, master)
    _mirror_to_drive(master_path, drive_step2)
    print(f"\n=== Step 2 (V2-B) Face Evaluation & Diagnostic COMPLETE ({master['total_elapsed_sec']}s) -> {master_path} ===", flush=True)


if __name__ == "__main__":
    main()
