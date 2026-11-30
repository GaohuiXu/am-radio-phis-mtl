"""
v2 Step 2 (V2-A): Human 17-Keypoint Pose Fair 3-Way Architectural Showdown.

Evaluates & trains all three pre-registered pose paths on official COCO
`person_keypoints_val2017` using the EXACT same `pycocotools COCOeval(iouType='keypoints')`
harness and mandatory 3-column person-box error attribution:
  - Col 1: GT person boxes (upper bound, iscrowd==0 & num_keypoints>0)
  - Col 2: `D0_in_ft` single-task full-FT detector boxes (person_AP 46.33 @ 384x512)
  - Col 3: `D3_joint_shared` true single-pass 4-in-1 boxes (person_AP 46.08 @ 384x512)
  - Col 3b (bonus): `D1_5t_frozen` zero-forgetting frozen boxes (person_AP 40.26 @ 384x512)

Three paths compared cleanly (zero strawman, zero protocol mixing):
  1. Path C (Tier-2 Ultra-Light ROI Cascade):
       `RTMPose-t` (3.333M / 0.687G/person) & `RTMPose-s` (5.468M / 1.330G/person),
       `256x192` body7 ONNX via ORT CUDA FP16 IOBinding (strictly asserting
       CUDAExecutionProvider, zero CPU fallback; FP32 parity check included).
  2. Path B (External Industrial Single-Stage Reference):
       `YOLO26n-pose` (3.679M / 10.264G) & `YOLO26s-pose` (11.809M / 29.153G) @ 640x640,
       explicitly tagged e2e (`nms=False`).
  3. Path B' (Strong Single-Model Single-Pass Competitor — ZERO second backbone):
       `SharedROIAlignPoseHead` (0.254M / 4.452G @ 384x512, N=4) on `D3_joint_shared`
       `s4/s8` shared pyramid, trained 24 epochs on COCO `person_keypoints_train2017`
       (strictly excluding `heldout_2500`, zero val2017 leakage) with SimCC KL loss +
       auxiliary 2D heatmap MSE supervision:
         - `P_shared_roialign_frozen`: D3 backbone 100% frozen (0.00% 4-task forgetting)
         - `P_shared_roialign_ft`:     D3 backbone unfrozen (500-step bb LR hold) +
                                       post-FT 4-task forgetting audit on official
                                       COCO val2017 Det & NYUv2 test @ 384x512!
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
from torch.utils.data import DataLoader, Dataset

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
    collate_det,
    evaluate_coco_split,
    get_coco_train_heldout_split,
    prepare_coco2017,
)
from v2_code.det_head import LiteFCOSDetector, Shared4In1Model, SharedROIAlignPoseHead


CONVNEXT_ARCH = "convnext_tiny.fb_in22k_ft_in1k_384"

COCO_FLIP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
)

RTMPOSE_ASSETS: Dict[str, Dict[str, str]] = {
    "rtmpose_t": {
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip",
        "zip_name": "rtmpose_t_onnx.zip",
        "license_note": "Apache-2.0 code; body7 ONNX weights (official COCO AP 65.9; prod deployment should verify/retrain COCO-only weights)",
    },
    "rtmpose_s": {
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        "zip_name": "rtmpose_s_onnx.zip",
        "license_note": "Apache-2.0 code; body7 ONNX weights (official COCO AP 69.7; prod deployment should verify/retrain COCO-only weights)",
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


def _download_file(url: str, dst: Path, timeout: int = 120) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(part, dst)
    return dst


def _expand_box_aspect(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    padding: float = 1.25,
    aspect_w_over_h: float = 0.75,
) -> Tuple[float, float, float, float]:
    """Expand xyxy box by `padding` and enforce `w/h = aspect_w_over_h` (RTMPose 192/256 = 0.75)."""
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = max(2.0, (x2 - x1) * padding)
    h = max(2.0, (y2 - y1) * padding)
    if w > aspect_w_over_h * h:
        h = w / aspect_w_over_h
    elif w < aspect_w_over_h * h:
        w = h * aspect_w_over_h
    return cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h


def _get_warp_matrix_mmpose(
    center: np.ndarray,
    scale: np.ndarray,
    output_size: Tuple[int, int] = (192, 256),
) -> np.ndarray:
    """Exact MMPose / rtmlib top-down affine transform matrix (no rotation)."""
    dst_w, dst_h = float(output_size[0]), float(output_size[1])
    src_w, src_h = float(scale[0]), float(scale[1])
    src_center = center.astype(np.float32)

    src_pts = np.zeros((3, 2), dtype=np.float32)
    src_pts[0] = src_center
    src_pts[1] = src_center + np.array([0.0, -0.5 * src_h], dtype=np.float32)
    src_pts[2] = src_center + np.array([-0.5 * src_w, 0.0], dtype=np.float32)

    dst_pts = np.zeros((3, 2), dtype=np.float32)
    dst_pts[0] = np.array([0.5 * dst_w, 0.5 * dst_h], dtype=np.float32)
    dst_pts[1] = np.array([0.5 * dst_w, 0.0], dtype=np.float32)
    dst_pts[2] = np.array([0.0, 0.5 * dst_h], dtype=np.float32)

    return cv2.getAffineTransform(src_pts, dst_pts)


def evaluate_coco_keypoints_json(
    coco_gt_kpt,
    results_json: List[Dict[str, Any]],
    img_ids: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Official pycocotools COCOeval(iouType='keypoints')."""
    from pycocotools.cocoeval import COCOeval

    if not results_json:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_M": 0.0, "AP_L": 0.0, "AR": 0.0, "num_preds": 0}

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt_kpt.loadRes(results_json)
        ev = COCOeval(coco_gt_kpt, coco_dt, "keypoints")
        if img_ids is not None:
            ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        s = ev.stats

    return {
        "AP": round(float(s[0] * 100.0), 2),
        "AP50": round(float(s[1] * 100.0), 2),
        "AP75": round(float(s[2] * 100.0), 2),
        "AP_M": round(float(s[3] * 100.0), 2),
        "AP_L": round(float(s[4] * 100.0), 2),
        "AR": round(float(s[5] * 100.0), 2),
        "num_preds": len(results_json),
    }


# ---------------------------------------------------------------------------
# Step 1 Checkpoint Loaders & Person Box Extractor (for 3-Column Attribution)
# ---------------------------------------------------------------------------


def load_step1_detector(ckpt_path: Path, is_shared_4in1: bool, device: str) -> nn.Module:
    assert ckpt_path.exists(), f"Missing Step 1 checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb = RADIOHybridStudent(arch=CONVNEXT_ARCH, pretrained=False, drop_path_rate=0.0).to(device)
    if is_shared_4in1:
        mtl = NativePyramidMTLModel(backbone=bb, mid_dim=128, normal_mid_dim=96, use_edge_refine=True).to(device)
        model: nn.Module = Shared4In1Model(mtl_model=mtl, num_classes=80, det_channels=128, det_convs=2).to(device)
    else:
        model = LiteFCOSDetector(backbone=bb, num_classes=80, feat_channels=128, num_convs=2).to(device)
    model.load_state_dict(_strip_compile_prefix(ck["model_state_dict"]), strict=True)
    model.eval()
    return model


@torch.no_grad()
def extract_person_boxes_coco_split(
    model: nn.Module,
    img_dir: Path,
    coco_json: Dict[str, Any],
    img_ids: List[int],
    hw: Tuple[int, int] = (384, 512),
    batch_size: int = 32,
    workers: int = 4,
    score_thresh: float = 0.05,
    nms_iou_thresh: float = 0.60,
    max_dets: int = 100,
    device: str = "cuda",
) -> Tuple[Dict[int, List[Tuple[float, float, float, float, float]]], Dict[str, Any]]:
    """
    Extract person detections (`category_id == 1`, contiguous label 0) on a COCO split
    in original image xyxy coordinates, and verify person_AP via pycocotools.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ds = COCODetDataset(img_dir, coco_json, img_ids, hw, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True, collate_fn=collate_det)
    det_head = model.det_head  # type: ignore[attr-defined]
    is_shared_4in1 = hasattr(model, "mtl")
    model.eval()

    person_contig = ds.cat_id_to_contig[1]
    boxes_by_img: Dict[int, List[Tuple[float, float, float, float, float]]] = {}
    det_json: List[Dict[str, Any]] = []
    t0 = time.time()

    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            if is_shared_4in1:
                pyr = model.mtl.forward_pyramid(imgs)  # type: ignore[attr-defined]
                cls_o, reg_o, ctr_o = det_head(pyr)
            else:
                cls_o, reg_o, ctr_o = model(imgs)
        dets = det_head.decode_predictions(
            cls_o,
            reg_o,
            ctr_o,
            hw,
            score_thresh=score_thresh,
            nms_iou_thresh=nms_iou_thresh,
            max_dets=max_dets,
        )
        for det, tgt in zip(dets, targets):
            sc = tgt["scale"]
            iid = int(tgt["image_id"])
            bxs = det["boxes"].cpu().numpy() / sc
            scs = det["scores"].cpu().numpy()
            lbs = det["labels"].cpu().numpy()
            p_list: List[Tuple[float, float, float, float, float]] = []
            for b, s, l in zip(bxs, scs, lbs):
                if int(l) == person_contig:
                    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                    sf = float(s)
                    p_list.append((x1, y1, x2, y2, sf))
                    det_json.append({
                        "image_id": iid,
                        "category_id": 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": sf,
                    })
            if p_list:
                p_list.sort(key=lambda t: t[4], reverse=True)
                boxes_by_img[iid] = p_list

    # Verify person bbox AP matches Step 1!
    coco_gt = COCO()
    coco_gt.dataset = coco_json
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(det_json) if det_json else None
        if coco_dt is not None:
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.imgIds = img_ids
            ev.params.catIds = [1]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            sp = ev.stats
        else:
            sp = [0.0] * 12

    meta = {
        "person_AP": round(float(sp[0] * 100.0), 2),
        "person_AP50": round(float(sp[1] * 100.0), 2),
        "person_AP75": round(float(sp[2] * 100.0), 2),
        "total_person_boxes": sum(len(v) for v in boxes_by_img.values()),
        "images_with_person": len(boxes_by_img),
        "extract_sec": round(time.time() - t0, 1),
    }
    return boxes_by_img, meta


def extract_gt_person_boxes_kpt(kpt_json: Dict[str, Any]) -> Dict[int, List[Tuple[float, float, float, float, float]]]:
    """
    Standard MMPose GT-box protocol: include only annotations with iscrowd==0,
    num_keypoints > 0, and positive box area (feeding num_keypoints==0 boxes causes
    spurious FPs because pycocotools ignores num_keypoints==0 GTs).
    """
    out: Dict[int, List[Tuple[float, float, float, float, float]]] = {}
    for ann in kpt_json["annotations"]:
        if ann.get("iscrowd", 0) != 0:
            continue
        if int(ann.get("num_keypoints", 0)) <= 0:
            continue
        x, y, w, h = ann["bbox"]
        if w <= 1.0 or h <= 1.0:
            continue
        out.setdefault(int(ann["image_id"]), []).append((float(x), float(y), float(x + w), float(y + h), 1.0))
    return out


# ---------------------------------------------------------------------------
# Path C: RTMPose-t / RTMPose-s (ORT CUDA FP16 IOBinding) Evaluator
# ---------------------------------------------------------------------------


class RTMPoseONNXRunner:
    """
    ORT CUDA FP16 IOBinding runner for OpenMMLab RTMPose ONNX SDK models.
    Auto-parses `pipeline.json` from the official zip to guarantee exact
    RGB/BGR channel order, mean/std normalization, and SimCC split ratio.
    """

    def __init__(self, zip_path: Path, work_dir: Path, use_fp16: bool = True, device_id: int = 0):
        import onnx
        import onnxruntime as ort

        extract_dir = work_dir / zip_path.stem
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            onnx_members = [m for m in zf.namelist() if m.endswith(".onnx")]
            assert onnx_members, f"No .onnx found inside {zip_path}"
            onnx_fp32 = extract_dir / Path(onnx_members[0]).name
            if not onnx_fp32.exists():
                with zf.open(onnx_members[0]) as src, open(onnx_fp32, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            pipe_members = [m for m in zf.namelist() if m.endswith("pipeline.json")]
            self.pipeline_cfg: Dict[str, Any] = {}
            if pipe_members:
                with zf.open(pipe_members[0]) as pf:
                    self.pipeline_cfg = json.loads(pf.read().decode("utf-8", errors="ignore"))

        # Parse exact preprocessing from pipeline.json (fallback to official RTMPose defaults)
        self.mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        self.to_rgb = True
        self.input_wh = (192, 256)
        self.simcc_split_ratio = 2.0

        def _walk_cfg(obj: Any) -> None:
            if isinstance(obj, dict):
                t = obj.get("type", "")
                if t in ("Normalize", "NormalizeImage"):
                    if "mean" in obj:
                        self.mean = np.array(obj["mean"], dtype=np.float32)
                    if "std" in obj:
                        self.std = np.array(obj["std"], dtype=np.float32)
                    if "to_rgb" in obj:
                        self.to_rgb = bool(obj["to_rgb"])
                    if "bgr_to_rgb" in obj:
                        self.to_rgb = bool(obj["bgr_to_rgb"])
                elif t == "SimCCLabel":
                    if "simcc_split_ratio" in obj:
                        self.simcc_split_ratio = float(obj["simcc_split_ratio"])
                for v in obj.values():
                    _walk_cfg(v)
            elif isinstance(obj, list):
                for v in obj:
                    _walk_cfg(v)

        _walk_cfg(self.pipeline_cfg)
        self.onnx_fp32 = onnx_fp32
        self.use_fp16 = use_fp16

        model_path = onnx_fp32
        if use_fp16:
            onnx_fp16 = onnx_fp32.with_name(onnx_fp32.stem + "_fp16safe.onnx")
            if not onnx_fp16.exists():
                from onnxconverter_common import float16 as ort_fp16

                m = onnx.load(str(onnx_fp32))
                safe_block = [
                    "Resize", "ReduceMean", "ReduceSum", "ReduceL2", "Pow", "Sqrt",
                    "Div", "Softmax", "LayerNormalization", "InstanceNormalization",
                    "MeanVarianceNormalization", "Exp", "Sigmoid", "GlobalAveragePool",
                ]
                m16 = ort_fp16.convert_float_to_float16(
                    m, keep_io_types=True, op_block_list=safe_block, disable_shape_infer=False
                )
                onnx.save(m16, str(onnx_fp16))
            model_path = onnx_fp16

        self.sess = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider"])
        assert "CUDAExecutionProvider" in self.sess.get_providers(), (
            f"ORT failed to bind CUDAExecutionProvider: {self.sess.get_providers()}"
        )
        self.in_name = self.sess.get_inputs()[0].name
        self.in_np_dtype = np.float16 if self.sess.get_inputs()[0].type == "tensor(float16)" else np.float32
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.device_id = device_id

    def run_batch(self, batch_nchw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched [N, 3, 256, 192] through ORT CUDAExecutionProvider via GPU IOBinding."""
        arr = np.ascontiguousarray(batch_nchw, dtype=self.in_np_dtype)
        t_in = torch.from_numpy(arr).to(f"cuda:{self.device_id}", non_blocking=False).contiguous()
        io_bind = self.sess.io_binding()
        io_bind.bind_input(
            name=self.in_name,
            device_type="cuda",
            device_id=self.device_id,
            element_type=self.in_np_dtype,
            shape=tuple(t_in.shape),
            buffer_ptr=t_in.data_ptr(),
        )
        for oname in self.out_names:
            io_bind.bind_output(oname, device_type="cuda", device_id=self.device_id)
        self.sess.run_with_iobinding(io_bind)
        outs = io_bind.copy_outputs_to_cpu()
        return outs[0].astype(np.float32), outs[1].astype(np.float32)

    def _preprocess_crop(self, img_rgb: np.ndarray, box_xyxy: Tuple[float, float, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ex1, ey1, ex2, ey2 = _expand_box_aspect(*box_xyxy, padding=1.25, aspect_w_over_h=192.0 / 256.0)
        center = np.array([0.5 * (ex1 + ex2), 0.5 * (ey1 + ey2)], dtype=np.float32)
        scale = np.array([ex2 - ex1, ey2 - ey1], dtype=np.float32)
        warp = _get_warp_matrix_mmpose(center, scale, output_size=self.input_wh)
        crop = cv2.warpAffine(img_rgb, warp, self.input_wh, flags=cv2.INTER_LINEAR)
        # img_rgb is already RGB; if pipeline.json had to_rgb=False, flip back to BGR
        if not self.to_rgb:
            crop = crop[:, :, ::-1]
        crop_f = (crop.astype(np.float32) - self.mean) / self.std
        return crop_f.transpose(2, 0, 1), center, scale

    def _decode_simcc(
        self,
        simcc_x: np.ndarray,
        simcc_y: np.ndarray,
        centers: np.ndarray,
        scales: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Decode [N, 17, 384] & [N, 17, 512] SimCC logits into original-image (x, y, score)."""
        x_idx = np.argmax(simcc_x, axis=-1).astype(np.float32)
        y_idx = np.argmax(simcc_y, axis=-1).astype(np.float32)
        x_val = np.max(simcc_x, axis=-1)
        y_val = np.max(simcc_y, axis=-1)
        scores = 0.5 * (x_val + y_val)
        locs = np.stack([x_idx, y_idx], axis=-1) / self.simcc_split_ratio  # [N, 17, 2] in (192, 256)
        wh = np.array([float(self.input_wh[0]), float(self.input_wh[1])], dtype=np.float32)
        kpts = locs / wh[None, None, :] * scales[:, None, :] + centers[:, None, :] - 0.5 * scales[:, None, :]
        return kpts, scores

    def evaluate_on_boxes(
        self,
        img_dir: Path,
        id_to_file: Dict[int, str],
        boxes_by_img: Dict[int, List[Tuple[float, float, float, float, float]]],
        coco_gt_kpt,
        flip_tta: bool = False,
        batch_size: int = 64,
        max_persons_per_img: int = 30,
        kpt_score_thr: float = 0.2,
        eval_img_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        results_json: List[Dict[str, Any]] = []
        pending_crops: List[np.ndarray] = []
        pending_meta: List[Tuple[int, float, np.ndarray, np.ndarray]] = []
        logged_stats = False

        def _flush() -> None:
            nonlocal logged_stats
            if not pending_crops:
                return
            arr = np.stack(pending_crops, axis=0)
            sx, sy = self.run_batch(arr)
            if flip_tta:
                arr_f = arr[:, :, :, ::-1].copy()
                sx_f, sy_f = self.run_batch(arr_f)
                sx_f = sx_f[:, :, ::-1].copy()
                for l_idx, r_idx in COCO_FLIP_PAIRS:
                    sx_f[:, [l_idx, r_idx]] = sx_f[:, [r_idx, l_idx]]
                    sy_f[:, [l_idx, r_idx]] = sy_f[:, [r_idx, l_idx]]
                sx = 0.5 * (sx + sx_f)
                sy = 0.5 * (sy + sy_f)
            if not logged_stats:
                print(
                    f"    [RTMPose diag] to_rgb={self.to_rgb} fp16={self.use_fp16} "
                    f"sx_range=[{sx.min():.2f}, {sx.max():.2f}] shape={sx.shape}",
                    flush=True,
                )
                logged_stats = True
            centers = np.stack([m[2] for m in pending_meta], axis=0)
            scales = np.stack([m[3] for m in pending_meta], axis=0)
            kpts, kscores = self._decode_simcc(sx, sy, centers, scales)
            for i, (iid, bscore, _, _) in enumerate(pending_meta):
                ks = np.clip(kscores[i], 0.0, None)
                valid = ks > kpt_score_thr
                mean_k = float(ks[valid].mean()) if valid.any() else float(ks.mean())
                inst_score = float(bscore) * mean_k
                kp_flat: List[float] = []
                for k in range(17):
                    kp_flat.extend([float(kpts[i, k, 0]), float(kpts[i, k, 1]), float(ks[k])])
                results_json.append({
                    "image_id": int(iid),
                    "category_id": 1,
                    "keypoints": kp_flat,
                    "score": inst_score,
                })
            pending_crops.clear()
            pending_meta.clear()

        for iid, boxes in boxes_by_img.items():
            fname = id_to_file.get(iid)
            if fname is None:
                continue
            img_bgr = cv2.imread(str(img_dir / fname))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            for x1, y1, x2, y2, bscore in boxes[:max_persons_per_img]:
                crop, c, s = self._preprocess_crop(img_rgb, (x1, y1, x2, y2))
                pending_crops.append(crop)
                pending_meta.append((iid, bscore, c, s))
                if len(pending_crops) >= batch_size:
                    _flush()
        _flush()

        metrics = evaluate_coco_keypoints_json(coco_gt_kpt, results_json, img_ids=eval_img_ids)
        metrics["eval_sec"] = round(time.time() - t0, 1)
        metrics["flip_tta"] = flip_tta
        metrics["fp16"] = self.use_fp16
        return metrics


# ---------------------------------------------------------------------------
# Path B: YOLO26n-pose / YOLO26s-pose (e2e nms=False @ 640x640)
# ---------------------------------------------------------------------------


def evaluate_yolo26_pose(
    model_name: str,
    img_dir: Path,
    kpt_json: Dict[str, Any],
    coco_gt_kpt,
    imgsz: int = 640,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Evaluate Ultralytics YOLO26n/s-pose on official COCO person_keypoints_val2017
    using the exact same pycocotools COCOeval(iouType='keypoints').
    Explicitly tagged as e2e (`nms=False`) @ 640x640.
    """
    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(model_name)
    imgs_info = sorted(kpt_json["images"], key=lambda x: x["id"])
    results_json: List[Dict[str, Any]] = []
    person_det_json: List[Dict[str, Any]] = []

    for start in range(0, len(imgs_info), batch_size):
        chunk = imgs_info[start : start + batch_size]
        paths = [str(img_dir / im["file_name"]) for im in chunk]
        preds = model.predict(
            source=paths,
            imgsz=imgsz,
            conf=0.001,
            half=True,
            max_det=100,
            verbose=False,
        )
        for im, r in zip(chunk, preds):
            iid = int(im["id"])
            if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
                continue
            b_xyxy = r.boxes.xyxy.cpu().numpy()
            b_conf = r.boxes.conf.cpu().numpy()
            k_xy = r.keypoints.xy.cpu().numpy()  # [N, 17, 2]
            k_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(k_xy.shape[:2], dtype=np.float32)
            for i in range(len(b_conf)):
                sc = float(b_conf[i])
                x1, y1, x2, y2 = b_xyxy[i]
                person_det_json.append({
                    "image_id": iid,
                    "category_id": 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": sc,
                })
                kp_flat: List[float] = []
                for k in range(17):
                    kp_flat.extend([float(k_xy[i, k, 0]), float(k_xy[i, k, 1]), float(k_conf[i, k])])
                results_json.append({
                    "image_id": iid,
                    "category_id": 1,
                    "keypoints": kp_flat,
                    "score": sc,
                })

    kpt_m = evaluate_coco_keypoints_json(coco_gt_kpt, results_json)
    # Also compute YOLO26 person box AP for complete context
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt_b = coco_gt_kpt.loadRes(person_det_json) if person_det_json else None
        if coco_dt_b is not None:
            ev_b = COCOeval(coco_gt_kpt, coco_dt_b, "bbox")
            ev_b.params.catIds = [1]
            ev_b.evaluate()
            ev_b.accumulate()
            ev_b.summarize()
            sb = ev_b.stats
        else:
            sb = [0.0] * 12

    kpt_m["person_bbox_AP"] = round(float(sb[0] * 100.0), 2)
    kpt_m["person_bbox_AP50"] = round(float(sb[1] * 100.0), 2)
    kpt_m["protocol"] = f"e2e (nms=False) @ {imgsz}x{imgsz} (Ultralytics FP16)"
    kpt_m["eval_sec"] = round(time.time() - t0, 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return kpt_m


# ---------------------------------------------------------------------------
# Path B': Strong Single-Model SharedROIAlignPoseHead (ZERO second backbone)
# ---------------------------------------------------------------------------


class COCOPoseFullImgDataset(Dataset):
    """
    Full-image aspect-preserving letterbox COCO keypoint dataset for Path B'
    (`SharedROIAlignPoseHead` on shared ConvNeXt-Tiny s4/s8 pyramid).
    Returns [3, H, W] image tensor + per-person expanded 3:4 ROI boxes & 17 keypoints
    in resized input coordinates.
    """

    def __init__(
        self,
        img_dir: Path,
        kpt_json: Dict[str, Any],
        img_ids: List[int],
        hw: Tuple[int, int] = (384, 512),
        is_train: bool = True,
        scale_jitter: Tuple[float, float] = (0.8, 1.2),
        max_persons_per_img: int = 16,
    ):
        self.img_dir = img_dir
        self.hw = hw
        self.is_train = is_train
        self.scale_jitter = scale_jitter
        self.max_persons_per_img = max_persons_per_img

        id_set = set(img_ids)
        id_to_img = {im["id"]: im for im in kpt_json["images"] if im["id"] in id_set}
        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in kpt_json["annotations"]:
            iid = ann["image_id"]
            if iid not in id_to_img:
                continue
            if ann.get("iscrowd", 0) != 0:
                continue
            if int(ann.get("num_keypoints", 0)) <= 0:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 2.0 or h <= 2.0:
                continue
            anns_by_img.setdefault(iid, []).append(ann)

        self.records: List[Dict[str, Any]] = []
        for iid in sorted(id_to_img.keys()):
            anns = anns_by_img.get(iid, [])
            if is_train and not anns:
                continue
            im = id_to_img[iid]
            self.records.append({
                "id": iid,
                "file_name": im["file_name"],
                "anns": anns,
            })

    def __len__(self) -> int:
        return len(self.records)

    def _build_sample(
        self,
        im: Image.Image,
        anns: List[Dict[str, Any]],
        s_jit: float,
        random_pos: bool,
    ) -> Tuple[np.ndarray, List[List[float]], List[np.ndarray], float]:
        H, W = self.hw
        ow, oh = im.size
        base_scale = min(W / ow, H / oh)
        scale = base_scale * s_jit
        nw = max(1, int(round(ow * scale)))
        nh = max(1, int(round(oh * scale)))
        im_r = im.resize((nw, nh), Image.BILINEAR)
        arr_r = np.asarray(im_r, dtype=np.uint8)

        if random_pos:
            if nw >= W:
                src_x = random.randint(0, nw - W)
                dst_x = 0
                cw = W
            else:
                src_x = 0
                dst_x = random.randint(0, W - nw)
                cw = nw
            if nh >= H:
                src_y = random.randint(0, nh - H)
                dst_y = 0
                ch = H
            else:
                src_y = 0
                dst_y = random.randint(0, H - nh)
                ch = nh
        else:
            src_x, src_y = 0, 0
            dst_x, dst_y = 0, 0
            cw, ch = min(W, nw), min(H, nh)

        canvas = np.full((H, W, 3), 114, dtype=np.uint8)
        canvas[dst_y : dst_y + ch, dst_x : dst_x + cw] = arr_r[src_y : src_y + ch, src_x : src_x + cw]
        dx = float(dst_x - src_x)
        dy = float(dst_y - src_y)

        rois: List[List[float]] = []
        kpts_list: List[np.ndarray] = []
        chosen_anns = anns
        if self.is_train and len(anns) > self.max_persons_per_img:
            chosen_anns = random.sample(anns, self.max_persons_per_img)

        for ann in chosen_anns:
            x, y, bw, bh = ann["bbox"]
            x1 = x * scale + dx
            y1 = y * scale + dy
            x2 = (x + bw) * scale + dx
            y2 = (y + bh) * scale + dy

            # Clip check: ensure person actually overlaps canvas
            cx1 = max(0.0, min(float(W), x1))
            cy1 = max(0.0, min(float(H), y1))
            cx2 = max(0.0, min(float(W), x2))
            cy2 = max(0.0, min(float(H), y2))
            if (cx2 - cx1) < 4.0 or (cy2 - cy1) < 4.0:
                continue

            # Expand to exact 1.25x 3:4 aspect ratio (matching RTMPose & ROI-Align 32x24!)
            ex1, ey1, ex2, ey2 = _expand_box_aspect(x1, y1, x2, y2, padding=1.25, aspect_w_over_h=0.75)

            # Mild box jitter during training so ROI-Align generalizes to real detector boxes
            if self.is_train:
                rw, rh = ex2 - ex1, ey2 - ey1
                sx_j = random.uniform(0.92, 1.08)
                sy_j = random.uniform(0.92, 1.08)
                tx_j = random.uniform(-0.06, 0.06) * rw
                ty_j = random.uniform(-0.06, 0.06) * rh
                rcx = 0.5 * (ex1 + ex2) + tx_j
                rcy = 0.5 * (ey1 + ey2) + ty_j
                rw_n = max(4.0, rw * sx_j)
                rh_n = max(4.0, rh * sy_j)
                ex1, ey1, ex2, ey2 = rcx - 0.5 * rw_n, rcy - 0.5 * rh_n, rcx + 0.5 * rw_n, rcy + 0.5 * rh_n

            kp = np.array(ann["keypoints"], dtype=np.float32).reshape(17, 3)
            kp_t = kp.copy()
            kp_t[:, 0] = kp[:, 0] * scale + dx
            kp_t[:, 1] = kp[:, 1] * scale + dy
            # Keep only visible/labeled keypoints inside expanded ROI
            in_roi = (
                (kp_t[:, 2] > 0)
                & (kp_t[:, 0] >= ex1)
                & (kp_t[:, 0] < ex2)
                & (kp_t[:, 1] >= ey1)
                & (kp_t[:, 1] < ey2)
            )
            if in_roi.sum() < 1:
                continue
            kp_t[~in_roi, 2] = 0.0
            rois.append([ex1, ey1, ex2, ey2])
            kpts_list.append(kp_t)

        return canvas, rois, kpts_list, scale

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        rec = self.records[idx]
        H, W = self.hw
        with Image.open(self.img_dir / rec["file_name"]) as raw:
            im = raw.convert("RGB")
            if self.is_train and random.random() < 0.5:
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.85, 1.15))
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.85, 1.15))
            if self.is_train and random.random() < 0.6:
                s_jit = random.uniform(self.scale_jitter[0], self.scale_jitter[1])
                arr, rois, kpts, scale = self._build_sample(im, rec["anns"], s_jit=s_jit, random_pos=True)
                if not rois:
                    arr, rois, kpts, scale = self._build_sample(im, rec["anns"], s_jit=1.0, random_pos=False)
            else:
                arr, rois, kpts, scale = self._build_sample(im, rec["anns"], s_jit=1.0, random_pos=False)

        if self.is_train and random.random() < 0.5 and rois:
            arr = arr[:, ::-1].copy()
            for r in rois:
                ox1, ox2 = r[0], r[2]
                r[0] = float(W) - ox2
                r[2] = float(W) - ox1
            for kp in kpts:
                vis = kp[:, 2] > 0
                kp[vis, 0] = float(W) - kp[vis, 0]
                for l_idx, r_idx in COCO_FLIP_PAIRS:
                    tmp = kp[l_idx].copy()
                    kp[l_idx] = kp[r_idx]
                    kp[r_idx] = tmp

        img_t = torch.from_numpy(arr).permute(2, 0, 1).float().mul_(1.0 / 255.0)
        rois_t = torch.tensor(rois, dtype=torch.float32) if rois else torch.zeros((0, 4), dtype=torch.float32)
        kpts_t = torch.tensor(np.stack(kpts, axis=0), dtype=torch.float32) if kpts else torch.zeros((0, 17, 3), dtype=torch.float32)
        return img_t, {"image_id": rec["id"], "scale": float(scale), "rois": rois_t, "keypoints": kpts_t}


def collate_pose(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


def compute_simcc_and_hm_loss(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    kpt_map: torch.Tensor,
    rois_xyxy: torch.Tensor,
    gt_kpts: torch.Tensor,
    simcc_sigma: float = 2.0,
    hm_sigma: float = 1.5,
    hm_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    MMPose-style SimCC 1D KL-Divergence loss + auxiliary 2D Gaussian heatmap MSE loss.
      simcc_x:   [N, 17, W_s] (96)
      simcc_y:   [N, 17, H_s] (128)
      kpt_map:   [N, 17, H_r, W_r] (32, 24)
      rois_xyxy: [N, 4] (x1, y1, x2, y2) in input-image pixels
      gt_kpts:   [N, 17, 3] (x, y, vis) in input-image pixels
    """
    N, K, W_s = simcc_x.shape
    H_s = simcc_y.shape[2]
    H_r, W_r = kpt_map.shape[2], kpt_map.shape[3]
    dev = simcc_x.device

    if N == 0:
        zero = simcc_x.sum() * 0.0
        return zero, {"loss_simcc": 0.0, "loss_hm": 0.0, "num_vis": 0}

    x1 = rois_xyxy[:, 0:1]
    y1 = rois_xyxy[:, 1:2]
    rw = (rois_xyxy[:, 2:3] - x1).clamp(min=1.0)
    rh = (rois_xyxy[:, 3:4] - y1).clamp(min=1.0)

    nx = (gt_kpts[:, :, 0] - x1) / rw  # [N, 17] in [0, 1)
    ny = (gt_kpts[:, :, 1] - y1) / rh  # [N, 17] in [0, 1)
    vis = (gt_kpts[:, :, 2] > 0) & (nx >= 0.0) & (nx < 1.0) & (ny >= 0.0) & (ny < 1.0)
    num_vis = int(vis.sum().item())
    if num_vis == 0:
        zero = simcc_x.sum() * 0.0 + kpt_map.sum() * 0.0
        return zero, {"loss_simcc": 0.0, "loss_hm": 0.0, "num_vis": 0}

    # 1. Soft 1D Gaussian SimCC targets
    tx = (nx * W_s).clamp(0.0, W_s - 1.0)  # [N, K]
    ty = (ny * H_s).clamp(0.0, H_s - 1.0)  # [N, K]
    grid_x = torch.arange(W_s, device=dev, dtype=torch.float32)[None, None, :]
    grid_y = torch.arange(H_s, device=dev, dtype=torch.float32)[None, None, :]
    tgt_x = torch.exp(-0.5 * ((grid_x - tx[:, :, None]) / simcc_sigma) ** 2)
    tgt_x = tgt_x / tgt_x.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    tgt_y = torch.exp(-0.5 * ((grid_y - ty[:, :, None]) / simcc_sigma) ** 2)
    tgt_y = tgt_y / tgt_y.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    log_px = F.log_softmax(simcc_x.float(), dim=-1)
    log_py = F.log_softmax(simcc_y.float(), dim=-1)
    # KL(target || pred) = sum target * (log(target) - log_pred)
    kl_x = (tgt_x * (torch.log(tgt_x.clamp(min=1e-8)) - log_px)).sum(dim=-1)
    kl_y = (tgt_y * (torch.log(tgt_y.clamp(min=1e-8)) - log_py)).sum(dim=-1)
    vis_f = vis.float()
    loss_simcc = (0.5 * (kl_x + kl_y) * vis_f).sum() / float(num_vis)

    # 2. Auxiliary 2D Gaussian heatmap MSE on kpt_map (forces sharp 2D spatial peaks before mean-pooling!)
    gx2 = torch.arange(W_r, device=dev, dtype=torch.float32)[None, None, None, :]
    gy2 = torch.arange(H_r, device=dev, dtype=torch.float32)[None, None, :, None]
    hx = (nx * W_r).clamp(0.0, W_r - 1.0)[:, :, None, None]
    hy = (ny * H_r).clamp(0.0, H_r - 1.0)[:, :, None, None]
    tgt_hm = torch.exp(-0.5 * (((gx2 - hx) ** 2 + (gy2 - hy) ** 2) / (hm_sigma ** 2)))
    pred_hm = torch.sigmoid(kpt_map.float())
    hm_err = ((pred_hm - tgt_hm) ** 2).mean(dim=(2, 3)) * vis_f
    loss_hm = hm_err.sum() / float(num_vis) * 20.0  # scaled to O(1) alongside KL

    loss_total = loss_simcc + hm_weight * loss_hm
    return loss_total, {
        "loss_simcc": float(loss_simcc.item()),
        "loss_hm": float(loss_hm.item()),
        "num_vis": num_vis,
    }


@torch.no_grad()
def evaluate_path_b_prime_on_boxes(
    backbone: RADIOHybridStudent,
    pose_head: SharedROIAlignPoseHead,
    img_dir: Path,
    id_to_file: Dict[int, str],
    boxes_by_img: Dict[int, List[Tuple[float, float, float, float, float]]],
    coco_gt_kpt,
    hw: Tuple[int, int] = (384, 512),
    batch_size: int = 32,
    flip_tta: bool = False,
    max_persons_per_img: int = 30,
    device: str = "cuda",
    eval_img_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Evaluate Path B' (`SharedROIAlignPoseHead` on shared ConvNeXt-Tiny pyramid)
    given any person-box source (`GT`, `D0_in_ft`, `D3_joint_shared`).
    """
    backbone.eval()
    pose_head.eval()
    H, W = hw
    img_ids = sorted(boxes_by_img.keys())
    results_json: List[Dict[str, Any]] = []
    t0 = time.time()

    for start in range(0, len(img_ids), batch_size):
        chunk_ids = img_ids[start : start + batch_size]
        imgs_list: List[torch.Tensor] = []
        rois_rows: List[List[float]] = []
        meta_rows: List[Tuple[int, float, float, float, float, float, float]] = []
        valid_b = 0

        for iid in chunk_ids:
            fname = id_to_file.get(iid)
            if fname is None:
                continue
            p_boxes = boxes_by_img.get(iid, [])[:max_persons_per_img]
            if not p_boxes:
                continue
            with Image.open(img_dir / fname) as raw:
                im = raw.convert("RGB")
                ow, oh = im.size
                sc = min(W / ow, H / oh)
                nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
                im_r = im.resize((nw, nh), Image.BILINEAR)
                canvas = np.full((H, W, 3), 114, dtype=np.uint8)
                canvas[:nh, :nw] = np.asarray(im_r, dtype=np.uint8)
            imgs_list.append(torch.from_numpy(canvas).permute(2, 0, 1).float().mul_(1.0 / 255.0))
            for x1, y1, x2, y2, bscore in p_boxes:
                ex1, ey1, ex2, ey2 = _expand_box_aspect(x1 * sc, y1 * sc, x2 * sc, y2 * sc, padding=1.25, aspect_w_over_h=0.75)
                rois_rows.append([float(valid_b), ex1, ey1, ex2, ey2])
                meta_rows.append((iid, float(sc), float(bscore), ex1, ey1, ex2, ey2))
            valid_b += 1

        if not imgs_list or not rois_rows:
            continue

        imgs_t = torch.stack(imgs_list, dim=0).to(device, non_blocking=True)
        rois_t = torch.tensor(rois_rows, dtype=torch.float32, device=device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pyr = backbone.forward_backbone(imgs_t, return_pyramid=True, only_pyramid=True)["pyramid"]
            sx, sy = pose_head(pyr, rois_t)
            px = F.softmax(sx.float(), dim=-1)
            py = F.softmax(sy.float(), dim=-1)

            if flip_tta:
                imgs_f = torch.flip(imgs_t, dims=[3])
                rois_f = rois_t.clone()
                rois_f[:, 1] = float(W) - rois_t[:, 3]
                rois_f[:, 3] = float(W) - rois_t[:, 1]
                pyr_f = backbone.forward_backbone(imgs_f, return_pyramid=True, only_pyramid=True)["pyramid"]
                sx_f, sy_f = pose_head(pyr_f, rois_f)
                px_f = torch.flip(F.softmax(sx_f.float(), dim=-1), dims=[2])
                py_f = F.softmax(sy_f.float(), dim=-1)
                for l_idx, r_idx in COCO_FLIP_PAIRS:
                    px_f[:, [l_idx, r_idx]] = px_f[:, [r_idx, l_idx]]
                    py_f[:, [l_idx, r_idx]] = py_f[:, [r_idx, l_idx]]
                px = 0.5 * (px + px_f)
                py = 0.5 * (py + py_f)

        x_val, x_idx = px.max(dim=-1)
        y_val, y_idx = py.max(dim=-1)
        x_idx_np = x_idx.cpu().numpy().astype(np.float32)
        y_idx_np = y_idx.cpu().numpy().astype(np.float32)
        kconf_np = (0.5 * (x_val + y_val)).cpu().numpy()

        W_s = float(pose_head.simcc_w)
        H_s = float(pose_head.simcc_h)
        for i, (iid, sc, bscore, ex1, ey1, ex2, ey2) in enumerate(meta_rows):
            rw = ex2 - ex1
            rh = ey2 - ey1
            xs = (ex1 + (x_idx_np[i] + 0.5) / W_s * rw) / sc
            ys = (ey1 + (y_idx_np[i] + 0.5) / H_s * rh) / sc
            ks = kconf_np[i]
            valid = ks > 0.05
            mean_k = float(ks[valid].mean()) if valid.any() else float(ks.mean())
            inst_score = float(bscore) * mean_k
            kp_flat: List[float] = []
            for k in range(17):
                kp_flat.extend([float(xs[k]), float(ys[k]), float(ks[k])])
            results_json.append({
                "image_id": int(iid),
                "category_id": 1,
                "keypoints": kp_flat,
                "score": inst_score,
            })

    metrics = evaluate_coco_keypoints_json(coco_gt_kpt, results_json, img_ids=eval_img_ids)
    metrics["eval_sec"] = round(time.time() - t0, 1)
    metrics["flip_tta"] = flip_tta
    return metrics


@torch.no_grad()
def evaluate_nyuv2_dense_4in1(
    model_4in1: Shared4In1Model,
    nyu_te_bank: GPUNYUv2Bank,
    batch_size: int = 16,
    device: str = "cuda",
) -> Dict[str, float]:
    model_4in1.eval()
    tracker = NYUv2MetricTracker(num_classes=13)
    for start in range(0, nyu_te_bank.n, batch_size):
        idx = torch.arange(start, min(start + batch_size, nyu_te_bank.n), device=device)
        b = nyu_te_bank.sample_batch(idx, augment=False)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            p_seg, p_dep, p_nrm = model_4in1.mtl(b["image"])
        tracker.update_seg(p_seg, b["seg"])
        tracker.update_depth(p_dep, b["depth"])
        tracker.update_normal(p_nrm, b["normal"])
    return tracker.compute()


def train_path_b_prime_arm(
    arm: str,
    freeze_bb: bool,
    d3_ckpt_path: Path,
    coco_root: Path,
    kpt_train_json: Dict[str, Any],
    kpt_val_json: Dict[str, Any],
    det_val_json: Dict[str, Any],
    coco_gt_kpt_val,
    coco_gt_kpt_train,
    coco_gt_det_val,
    train_ids: List[int],
    heldout_ids: List[int],
    box_sources_val: Dict[str, Dict[int, List[Tuple[float, float, float, float, float]]]],
    nyu_te_bank: GPUNYUv2Bank,
    out_root: Path,
    drive_root: Path,
    epochs: int = 24,
    batch_size_override: int = 0,
    workers: int = 6,
    seed: int = 42,
    resume: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    seed_everything(seed)
    hw = (384, 512)
    t_arm = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if batch_size_override > 0:
        bs = batch_size_override
    elif vram_gb >= 35.0:
        bs = 64 if freeze_bb else 48
    else:
        bs = 48 if freeze_bb else 32

    lr_head = (1.5e-3 if freeze_bb else 1.2e-3) * math.sqrt(bs / 32.0)
    lr_bb = 0.0 if freeze_bb else (5.0e-5 * math.sqrt(bs / 32.0))

    arm_dir = out_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    drive_arm = (drive_root / "v2_step2" / "pose" / arm) if drive_root.exists() else None
    ckpt_latest_local = arm_dir / "latest_ckpt.pt"
    ckpt_last_local = arm_dir / "last.pt"
    summary_path = arm_dir / "summary.json"

    print(
        f"\n================ Path B' Arm: {arm} (freeze_bb={freeze_bb}, B={bs}, "
        f"lr_head={lr_head:.2e}, lr_bb={lr_bb:.2e}, ep={epochs}) ================",
        flush=True,
    )

    model_4in1 = load_step1_detector(d3_ckpt_path, is_shared_4in1=True, device=device)
    backbone = model_4in1.mtl.backbone
    pose_head = SharedROIAlignPoseHead(
        s4_dim=96, s8_dim=192, pose_dim=128, num_keypoints=17, roi_hw=(32, 24), simcc_split=4
    ).to(device)

    for p in model_4in1.parameters():
        p.requires_grad = False
    if not freeze_bb:
        for p in backbone.parameters():
            p.requires_grad = True
    for p in pose_head.parameters():
        p.requires_grad = True

    train_ds = COCOPoseFullImgDataset(coco_root / "train2017", kpt_train_json, train_ids, hw=hw, is_train=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_pose,
        persistent_workers=(workers > 0),
    )

    # Held-out GT person boxes for leak-free training diagnostics (subset of train2017 heldout_2500!)
    heldout_set = set(heldout_ids)
    kpt_train_id_to_file = {im["id"]: im["file_name"] for im in kpt_train_json["images"]}
    heldout_gt_boxes: Dict[int, List[Tuple[float, float, float, float, float]]] = {}
    for ann in kpt_train_json["annotations"]:
        iid = int(ann["image_id"])
        if iid not in heldout_set or ann.get("iscrowd", 0) != 0 or int(ann.get("num_keypoints", 0)) <= 0:
            continue
        x, y, w, h = ann["bbox"]
        if w > 1.0 and h > 1.0:
            heldout_gt_boxes.setdefault(iid, []).append((float(x), float(y), float(x + w), float(y + h), 1.0))

    steps_per_ep = len(train_loader)
    total_steps = steps_per_ep * epochs
    head_warmup = min(500, max(1, steps_per_ep // 2))
    bb_hold_steps = 500 if not freeze_bb else 0

    param_groups: List[Dict[str, Any]] = [{"params": list(pose_head.parameters()), "lr": lr_head, "weight_decay": 1e-4}]
    lr_lambdas = [
        lambda s: (s + 1) / head_warmup
        if s < head_warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - head_warmup) / max(1, total_steps - head_warmup)))
    ]
    if not freeze_bb:
        param_groups.append({"params": [p for p in backbone.parameters() if p.requires_grad], "lr": lr_bb, "weight_decay": 1e-4})
        lr_lambdas.append(
            lambda s: 0.0
            if s < bb_hold_steps
            else (
                (s - bb_hold_steps + 1) / head_warmup
                if s < bb_hold_steps + head_warmup
                else 0.05
                + 0.95
                * 0.5
                * (1.0 + math.cos(math.pi * (s - bb_hold_steps - head_warmup) / max(1, total_steps - bb_hold_steps - head_warmup)))
            )
        )

    try:
        opt = torch.optim.AdamW(param_groups, fused=True)
    except Exception:
        opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambdas)

    start_ep = 1
    history: List[Dict[str, Any]] = []
    if resume:
        if not ckpt_latest_local.exists() and drive_arm is not None and (drive_arm / "latest_ckpt.pt").exists():
            shutil.copyfile(drive_arm / "latest_ckpt.pt", ckpt_latest_local)
        if ckpt_latest_local.exists():
            ck = torch.load(ckpt_latest_local, map_location="cpu", weights_only=False)
            pose_head.load_state_dict(ck["pose_head_state_dict"], strict=True)
            if not freeze_bb and "backbone_state_dict" in ck:
                backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
            opt.load_state_dict(ck["optimizer_state_dict"])
            sched.load_state_dict(ck["scheduler_state_dict"])
            start_ep = int(ck["epoch"]) + 1
            history = list(ck.get("history", []))
            print(f"  [Resume] Restored {arm} from epoch {start_ep - 1}", flush=True)

    print(
        f"  [{arm}] train_kpt_imgs={len(train_ds)} steps/ep={steps_per_ep} "
        f"heldout_kpt_imgs={len(heldout_gt_boxes)}",
        flush=True,
    )

    for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        pose_head.train()
        backbone.eval() if freeze_bb else backbone.train()
        torch.cuda.reset_peak_memory_stats()

        sum_loss, sum_simcc, sum_hm, n_steps, n_vis_tot = 0.0, 0.0, 0.0, 0, 0
        for step, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            rois_list: List[torch.Tensor] = []
            kpts_list: List[torch.Tensor] = []
            for bi, t in enumerate(targets):
                if t["rois"].shape[0] == 0:
                    continue
                b_col = torch.full((t["rois"].shape[0], 1), float(bi), dtype=torch.float32)
                rois_list.append(torch.cat([b_col, t["rois"]], dim=1))
                kpts_list.append(t["keypoints"])
            if not rois_list:
                sched.step()
                continue

            rois_t = torch.cat(rois_list, dim=0).to(device, non_blocking=True)
            kpts_t = torch.cat(kpts_list, dim=0).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                if freeze_bb:
                    with torch.no_grad():
                        pyr = backbone.forward_backbone(imgs, return_pyramid=True, only_pyramid=True)["pyramid"]
                else:
                    pyr = backbone.forward_backbone(imgs, return_pyramid=True, only_pyramid=True)["pyramid"]
                sx, sy, hm = pose_head(pyr, rois_t, return_heatmap=True)
                loss, parts = compute_simcc_and_hm_loss(sx, sy, hm, rois_t[:, 1:5], kpts_t)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(pose_head.parameters()) + ([] if freeze_bb else [p for p in backbone.parameters() if p.requires_grad]),
                max_norm=5.0,
            )
            opt.step()
            sched.step()

            sum_loss += float(loss.item())
            sum_simcc += parts["loss_simcc"]
            sum_hm += parts["loss_hm"]
            n_vis_tot += parts["num_vis"]
            n_steps += 1

            if step % max(1, steps_per_ep // 3) == 0 or step == steps_per_ep:
                dt = time.time() - t_ep
                print(
                    f"  [{arm} ep {ep:02d}/{epochs}] step {step:4d}/{steps_per_ep} "
                    f"loss={sum_loss/n_steps:.4f} (simcc={sum_simcc/n_steps:.4f} hm={sum_hm/n_steps:.4f}) "
                    f"lr_h={opt.param_groups[0]['lr']:.2e} {(step*bs)/max(0.1,dt):.1f} img/s",
                    flush=True,
                )

        ep_sec = time.time() - t_ep
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        ep_rec: Dict[str, Any] = {
            "epoch": ep,
            "train_loss": round(sum_loss / max(1, n_steps), 4),
            "train_simcc": round(sum_simcc / max(1, n_steps), 4),
            "train_hm": round(sum_hm / max(1, n_steps), 4),
            "epoch_sec": round(ep_sec, 1),
            "img_per_sec": round((n_steps * bs) / max(0.1, ep_sec), 1),
            "peak_vram_gb": round(peak_gb, 2),
        }

        if ep in (6, 12, 18, epochs):
            ho_m = evaluate_path_b_prime_on_boxes(
                backbone,
                pose_head,
                coco_root / "train2017",
                kpt_train_id_to_file,
                heldout_gt_boxes,
                coco_gt_kpt_train,
                hw=hw,
                batch_size=32,
                flip_tta=False,
                device=device,
                eval_img_ids=heldout_ids,
            )
            ep_rec["heldout_gt_boxes_no_flip"] = ho_m
            print(
                f"  >>> [{arm} ep {ep:02d}] HELD-OUT GT-BOX POSE: "
                f"AP={ho_m['AP']:.2f} AP50={ho_m['AP50']:.2f} AP75={ho_m['AP75']:.2f} ({ho_m['eval_sec']}s)",
                flush=True,
            )

        history.append(ep_rec)
        torch.save(
            {
                "arm": arm,
                "epoch": ep,
                "pose_head_state_dict": pose_head.state_dict(),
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

    # Final ONE-SHOT official COCO person_keypoints_val2017 across ALL 3 box columns!
    kpt_val_id_to_file = {im["id"]: im["file_name"] for im in kpt_val_json["images"]}
    official_val_3col: Dict[str, Any] = {}
    for col_name, col_boxes in box_sources_val.items():
        if col_name == "D1_5t_frozen_boxes":
            continue
        m_nf = evaluate_path_b_prime_on_boxes(
            backbone, pose_head, coco_root / "val2017", kpt_val_id_to_file, col_boxes, coco_gt_kpt_val, hw=hw, flip_tta=False, device=device
        )
        m_ft = evaluate_path_b_prime_on_boxes(
            backbone, pose_head, coco_root / "val2017", kpt_val_id_to_file, col_boxes, coco_gt_kpt_val, hw=hw, flip_tta=True, device=device
        )
        official_val_3col[col_name] = {"no_flip": m_nf, "flip_tta": m_ft}
        print(
            f"  >>> [{arm}] OFFICIAL val2017 ({col_name}): "
            f"no_flip AP={m_nf['AP']:.2f} (AP50={m_nf['AP50']:.2f}, AP75={m_nf['AP75']:.2f}) | "
            f"flip_tta AP={m_ft['AP']:.2f}",
            flush=True,
        )

    # For unfrozen arm, measure EXACT 4-task forgetting on official COCO val2017 Det & NYUv2 test!
    forgetting_audit: Optional[Dict[str, Any]] = None
    if not freeze_bb:
        print(f"  [{arm}] Running post-pose-FT 4-task forgetting audit (COCO val2017 Det + NYUv2 test)...", flush=True)
        val_det_ids = sorted(im["id"] for im in det_val_json["images"])
        val_det_ds = COCODetDataset(coco_root / "val2017", det_val_json, val_det_ids, hw, is_train=False)
        val_det_loader = DataLoader(val_det_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_det)
        det_after = evaluate_coco_split(model_4in1, val_det_loader, coco_gt_det_val, val_det_ids, val_det_ds.contig_to_cat_id, hw, device=device)
        nyu_after = evaluate_nyuv2_dense_4in1(model_4in1, nyu_te_bank, batch_size=16, device=device)
        forgetting_audit = {
            "coco_val2017_det_after_pose_ft": det_after,
            "nyuv2_test_384x512_after_pose_ft": nyu_after,
        }
        print(f"  >>> [{arm}] AFTER POSE-FT DET: AP={det_after['AP']} person_AP={det_after['person_AP']}", flush=True)
        print(f"  >>> [{arm}] AFTER POSE-FT NYU: {nyu_after}", flush=True)

    final_summary: Dict[str, Any] = {
        "arm": arm,
        "status": "completed",
        "freeze_bb": freeze_bb,
        "epochs": epochs,
        "batch_size": bs,
        "lr_head": round(lr_head, 6),
        "lr_bb": round(lr_bb, 6),
        "seed": seed,
        "pose_head_params_M": round(sum(p.numel() for p in pose_head.parameters()) / 1e6, 3),
        "official_coco_val2017_3col": official_val_3col,
        "forgetting_audit_4task": forgetting_audit,
        "history": history,
        "total_elapsed_sec": round(time.time() - t_arm, 1),
    }

    torch.save(
        {
            "arm": arm,
            "freeze_bb": freeze_bb,
            "pose_head_state_dict": pose_head.state_dict(),
            "backbone_state_dict": backbone.state_dict() if not freeze_bb else None,
            "official_coco_val2017_3col": official_val_3col,
        },
        ckpt_last_local,
    )
    _atomic_write_json(summary_path, final_summary)
    _mirror_to_drive(ckpt_last_local, drive_arm)
    _mirror_to_drive(summary_path, drive_arm)
    ckpt_latest_local.unlink(missing_ok=True)

    del model_4in1, pose_head, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return final_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Step 2 (V2-A): Human 17-Keypoint Pose 3-Way Evaluation & Training")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "eval_baselines", "train_path_b_prime"])
    parser.add_argument("--arms", type=str, default="P_shared_roialign_frozen,P_shared_roialign_ft")
    parser.add_argument("--out-dir", type=str, default="/content/v2_step2_pose_out")
    parser.add_argument("--work-dir", type=str, default="/content/v2_step2_pose_work")
    parser.add_argument("--coco-root", type=str, default="/content/coco2017")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/multi_teacher_distill")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=0)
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
    coco_root = Path(args.coco_root).expanduser()
    drive_root = Path(args.drive_root).expanduser()
    drive_step1 = drive_root / "v2_step1"
    drive_step2 = drive_root / "v2_step2" / "pose" if drive_root.exists() else None

    print("=== v2 Step 2 (V2-A): Human 17-Keypoint Pose 3-Way Showdown ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB)", flush=True)

    # 1. Prepare COCO 2017 (skip 19GB train2017 download in eval_baselines mode!)
    need_train = args.mode != "eval_baselines"
    drive_coco_cache = (drive_root / "coco2017_zips") if drive_root.exists() else None
    prep_timings = prepare_coco2017(
        coco_root, include_val=True, drive_cache_dir=drive_coco_cache, include_train=need_train
    )

    from pycocotools.coco import COCO

    ann_dir = coco_root / "annotations"
    det_val_json = json.loads((ann_dir / "instances_val2017.json").read_text())
    kpt_val_json = json.loads((ann_dir / "person_keypoints_val2017.json").read_text())
    train_ids: List[int] = []
    heldout_ids: List[int] = []
    kpt_train_json: Dict[str, Any] = {}
    coco_gt_kpt_train = None

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt_kpt_val = COCO(str(ann_dir / "person_keypoints_val2017.json"))
        coco_gt_det_val = COCO(str(ann_dir / "instances_val2017.json"))
        if need_train:
            det_train_json = json.loads((ann_dir / "instances_train2017.json").read_text())
            kpt_train_json = json.loads((ann_dir / "person_keypoints_train2017.json").read_text())
            train_ids, heldout_ids = get_coco_train_heldout_split(det_train_json, n_heldout=2500, seed=42)
            coco_gt_kpt_train = COCO(str(ann_dir / "person_keypoints_train2017.json"))

    val_ids = sorted(im["id"] for im in det_val_json["images"])
    kpt_val_id_to_file = {im["id"]: im["file_name"] for im in kpt_val_json["images"]}

    master_path = out_root / "step2_pose_master_summary.json"
    master: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "coco_prep_timings": prep_timings,
        "detector_person_box_audit": {},
        "path_c_rtmpose": {},
        "path_b_yolo26_pose": {},
        "path_b_prime_roialign": {},
    }
    if not args.no_resume and master_path.exists():
        master = json.loads(master_path.read_text())

    # 2. Extract official COCO val2017 person boxes from Step 1 checkpoints (cached outside out_root!)
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    box_sources_val: Dict[str, Dict[int, List[Tuple[float, float, float, float, float]]]] = {
        "GT_boxes": extract_gt_person_boxes_kpt(kpt_val_json),
    }
    step1_ckpts = [
        ("D3_joint_shared_boxes", drive_step1 / "D3_joint_shared" / "last.pt", True),
        ("D0_in_ft_boxes", drive_step1 / "D0_in_ft" / "last.pt", False),
        ("D1_5t_frozen_boxes", drive_step1 / "D1_5t_frozen" / "last.pt", False),
    ]
    for box_key, ck_p, is_4in1 in step1_ckpts:
        if not ck_p.exists():
            print(f"  [Warn] Skipping missing Step 1 checkpoint: {ck_p}", flush=True)
            continue
        cache_p = work_dir / f"cached_{box_key}.json"
        if cache_p.exists():
            raw_c = json.loads(cache_p.read_text())
            box_sources_val[box_key] = {int(k): [tuple(x) for x in v] for k, v in raw_c["boxes"].items()}
            master["detector_person_box_audit"][box_key] = raw_c["meta"]
        else:
            print(f"\n  [Step 1 Boxes] Extracting official val2017 person boxes from {ck_p.name} ({box_key})...", flush=True)
            det_m = load_step1_detector(ck_p, is_shared_4in1=is_4in1, device=device)
            b_map, b_meta = extract_person_boxes_coco_split(det_m, coco_root / "val2017", det_val_json, val_ids, device=device)
            box_sources_val[box_key] = b_map
            master["detector_person_box_audit"][box_key] = b_meta
            _atomic_write_json(cache_p, {"meta": b_meta, "boxes": {str(k): v for k, v in b_map.items()}})
            print(f"    -> {box_key}: person_AP={b_meta['person_AP']} (AP50={b_meta['person_AP50']}, {b_meta['total_person_boxes']} boxes)", flush=True)
            del det_m
            gc.collect()
            torch.cuda.empty_cache()

    _atomic_write_json(master_path, master)

    # 3. Path C (RTMPose-t & RTMPose-s) + Path B (YOLO26n-pose & YOLO26s-pose)
    if args.mode in ("all", "eval_baselines"):
        models_dir = work_dir / "tier2_models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for rtm_key, cfg in RTMPOSE_ASSETS.items():
            if rtm_key in master["path_c_rtmpose"] and not args.no_resume:
                print(f"  [Skip] {rtm_key} already evaluated.", flush=True)
                continue
            print(f"\n=== [Path C] Evaluating {rtm_key} (ORT CUDA FP16 IOBinding, 3+1 Box Columns) ===", flush=True)
            z_p = _download_file(cfg["url"], models_dir / cfg["zip_name"])
            runner_fp16 = RTMPoseONNXRunner(z_p, models_dir, use_fp16=True)

            # Quick FP32 + channel-order sanity check on GT boxes (first 300 images)
            runner_fp32 = RTMPoseONNXRunner(z_p, models_dir, use_fp16=False)
            gt_300_ids = sorted(box_sources_val["GT_boxes"].keys())[:300]
            gt_300 = {k: box_sources_val["GT_boxes"][k] for k in gt_300_ids}
            m_32_sub = runner_fp32.evaluate_on_boxes(
                coco_root / "val2017", kpt_val_id_to_file, gt_300, coco_gt_kpt_val, flip_tta=False, eval_img_ids=gt_300_ids
            )
            # Guard against BGR/RGB mismatch in MMDeploy ONNX export
            if m_32_sub["AP"] < 45.0:
                alt_rgb = not runner_fp32.to_rgb
                runner_fp32.to_rgb = alt_rgb
                m_32_alt = runner_fp32.evaluate_on_boxes(
                    coco_root / "val2017", kpt_val_id_to_file, gt_300, coco_gt_kpt_val, flip_tta=False, eval_img_ids=gt_300_ids
                )
                print(f"    [Channel Check] orig to_rgb={not alt_rgb} AP={m_32_sub['AP']:.2f} vs alt to_rgb={alt_rgb} AP={m_32_alt['AP']:.2f}", flush=True)
                if m_32_alt["AP"] > m_32_sub["AP"]:
                    runner_fp16.to_rgb = alt_rgb
                    m_32_sub = m_32_alt
                else:
                    runner_fp32.to_rgb = not alt_rgb
            m_16_sub = runner_fp16.evaluate_on_boxes(
                coco_root / "val2017", kpt_val_id_to_file, gt_300, coco_gt_kpt_val, flip_tta=False, eval_img_ids=gt_300_ids
            )
            fp16_diff = round(m_16_sub["AP"] - m_32_sub["AP"], 2)
            use_fp32_fallback = abs(fp16_diff) > 0.5
            active_runner = runner_fp32 if use_fp32_fallback else runner_fp16
            eval_prec = "fp32_cuda_fallback" if use_fp32_fallback else "fp16_cuda"
            res_rtm: Dict[str, Any] = {
                "license_note": cfg["license_note"],
                "to_rgb": active_runner.to_rgb,
                "eval_precision": eval_prec,
                "fp16_vs_fp32_parity_gt300": {"fp32_AP": m_32_sub["AP"], "fp16_AP": m_16_sub["AP"], "diff": fp16_diff},
            }
            print(
                f"    [FP16 Parity GT-300] to_rgb={active_runner.to_rgb} FP32={m_32_sub['AP']:.2f} vs FP16={m_16_sub['AP']:.2f} "
                f"-> active={eval_prec}",
                flush=True,
            )
            if use_fp32_fallback:
                del runner_fp16
            else:
                del runner_fp32

            for col_name, col_boxes in box_sources_val.items():
                m_nf = active_runner.evaluate_on_boxes(coco_root / "val2017", kpt_val_id_to_file, col_boxes, coco_gt_kpt_val, flip_tta=False)
                col_entry: Dict[str, Any] = {"no_flip": m_nf}
                if col_name in ("GT_boxes", "D0_in_ft_boxes", "D3_joint_shared_boxes"):
                    m_ft = active_runner.evaluate_on_boxes(coco_root / "val2017", kpt_val_id_to_file, col_boxes, coco_gt_kpt_val, flip_tta=True)
                    col_entry["flip_tta"] = m_ft
                    print(f"    [{rtm_key} | {col_name}] no_flip AP={m_nf['AP']:.2f} (AP50={m_nf['AP50']:.2f}) | flip_tta AP={m_ft['AP']:.2f}", flush=True)
                else:
                    print(f"    [{rtm_key} | {col_name}] no_flip AP={m_nf['AP']:.2f} (AP50={m_nf['AP50']:.2f})", flush=True)
                res_rtm[col_name] = col_entry

            master["path_c_rtmpose"][rtm_key] = res_rtm
            _atomic_write_json(master_path, master)
            _mirror_to_drive(master_path, drive_step2)
            del active_runner
            gc.collect()
            torch.cuda.empty_cache()

        models_dir = work_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for yname in ("yolo26n-pose.pt", "yolo26s-pose.pt"):
            if yname in master["path_b_yolo26_pose"] and not args.no_resume:
                print(f"  [Skip] {yname} already evaluated.", flush=True)
                continue
            print(f"\n=== [Path B] Evaluating {yname} (e2e nms=False @ 640x640) ===", flush=True)
            try:
                ym = evaluate_yolo26_pose(str(models_dir / yname), coco_root / "val2017", kpt_val_json, coco_gt_kpt_val, imgsz=640)
                master["path_b_yolo26_pose"][yname] = ym
                print(
                    f"    [{yname}] e2e Pose AP={ym['AP']:.2f} (AP50={ym['AP50']:.2f}, AP75={ym['AP75']:.2f}) | "
                    f"person_bbox_AP={ym['person_bbox_AP']:.2f} ({ym['eval_sec']}s)",
                    flush=True,
                )
            except Exception as exc:
                master["path_b_yolo26_pose"][yname] = {"error": str(exc)[:300]}
                print(f"    [Warn] {yname} failed: {exc}", flush=True)
            _atomic_write_json(master_path, master)
            _mirror_to_drive(master_path, drive_step2)

    # 4. Path B': Strong Single-Model SharedROIAlignPoseHead (24 ep, Frozen vs Unfrozen + 4-task forgetting audit)
    if args.mode in ("all", "train_path_b_prime"):
        from datasets import load_dataset

        nyu = load_dataset("tanganke/nyuv2")
        test_key = "val" if "val" in nyu else "test"
        nyu_te_bank = GPUNYUv2Bank(NYUv2MTLDataset(nyu[test_key], is_train=False, out_hw=(384, 512)).samples, device=device)
        d3_ckpt_path = drive_step1 / "D3_joint_shared" / "last.pt"

        arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
        for arm in arm_list:
            if arm in master["path_b_prime_roialign"] and master["path_b_prime_roialign"][arm].get("status") == "completed" and not args.no_resume:
                print(f"  [Skip] Path B' arm {arm} already completed.", flush=True)
                continue
            freeze_bb = "frozen" in arm.lower()
            arm_res = train_path_b_prime_arm(
                arm=arm,
                freeze_bb=freeze_bb,
                d3_ckpt_path=d3_ckpt_path,
                coco_root=coco_root,
                kpt_train_json=kpt_train_json,
                kpt_val_json=kpt_val_json,
                det_val_json=det_val_json,
                coco_gt_kpt_val=coco_gt_kpt_val,
                coco_gt_kpt_train=coco_gt_kpt_train,
                coco_gt_det_val=coco_gt_det_val,
                train_ids=train_ids,
                heldout_ids=heldout_ids,
                box_sources_val=box_sources_val,
                nyu_te_bank=nyu_te_bank,
                out_root=out_root,
                drive_root=drive_root,
                epochs=args.epochs,
                batch_size_override=args.batch_size,
                workers=args.workers,
                seed=args.seed,
                resume=not args.no_resume,
                device=device,
            )
            master["path_b_prime_roialign"][arm] = arm_res
            master["total_elapsed_sec"] = round(time.time() - t_all, 1)
            _atomic_write_json(master_path, master)
            _mirror_to_drive(master_path, drive_step2)

    master["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _atomic_write_json(master_path, master)
    _mirror_to_drive(master_path, drive_step2)
    print(f"\n=== Step 2 (V2-A) Pose Showdown COMPLETE ({master['total_elapsed_sec']}s) -> {master_path} ===", flush=True)


if __name__ == "__main__":
    main()
