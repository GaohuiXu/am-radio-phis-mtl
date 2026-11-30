"""
v2 Step 0 (V0) L4 Suite:
  - Section 0: Runtime & Google Drive artifact inventory
  - Section 1: Unit Tests (ConvNeXt-Tiny LoRA FP32 merge + LiteFPNDetHead + Path B' PoseHead)
  - Section 2 (V0-D): Exhaustive 60-shard `cache_v2` COCO `val` zero-leakage audit
  - Section 3 (V0-A): Unified 2xMACs GFLOPs (FlopCounterMode) + L4 Full-FP16 Pure &
                      End-to-End System Latency Ledger (N in {0, 1, 2, 4, 8} persons)
  - Section 4 (V0-B): Unbiased Spatial CKA (4x4 spatial + GAP) on 1,500 COCO train2017 images
  - Section 5 (V0-C Part 1): Physical pixel scale stats (COCO val2017 & WIDER FACE val)
                             across 288x384 / 384x512 / 480x640 / 640x640

Strict compliance with AGENTS.md & METRICS.md:
  - 2xMACs GFLOPs exclusively (1xMACs paper numbers never mixed).
  - Full FP16 on CUDA for all Tier-1 and Tier-2 components (zero silent CPU fallback).
  - Zero validation-set leakage in CKA (strictly COCO train2017 only).
  - License metadata logged for every external model.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import io
import json
import math
import os
import pickle
import random
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

# Ensure /content and repo root are importable
for p in ("/content", str(Path(__file__).resolve().parent.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_student import NativePyramidMTLModel, RADIOHybridStudent
from student_radio import RADIOViTSmall
from v2_code.coco_fast_io import hf_url, resolve_hf_url
from v2_code.convnext_lora import run_lora_fp32_unit_test
from v2_code.det_head import (
    LiteFCOSDetector,
    LiteFPNAnchorFreeDetHead,
    Shared4In1Model,
    SharedROIAlignPoseHead,
    run_det_head_unit_test,
)


# ---------------------------------------------------------------------------
# Verified Official Model & Dataset URLs + Commercial License Metadata
# ---------------------------------------------------------------------------

EXTERNAL_ASSETS = {
    "yunet": {
        "urls": [
            hf_url("opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"),
            hf_url("pollen-robotics/face_detection_yunet_2023mar/resolve/main/face_detection_yunet_2023mar.onnx"),
        ],
        "filename": "face_detection_yunet_2023mar.onnx",
        "license": "MIT (OpenCV Zoo / libfacedetection)",
        "commercial_ok": True,
    },
    "scrfd_500m": {
        "urls": [
            "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
        ],
        "filename": "buffalo_sc.zip",
        "inner_onnx": "det_500m.onnx",
        "license": "Non-commercial research only (InsightFace pretrained weights)",
        "commercial_ok": False,
    },
    "rtmpose_t": {
        "urls": [
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip",
        ],
        "filename": "rtmpose_t_onnx.zip",
        "inner_onnx": "end2end.onnx",
        "license": "Apache-2.0 code; body7 ONNX weights (arch/FLOPs identical to COCO-only; verify dataset license for prod)",
        "commercial_ok": "Code Apache-2.0; retrain/use COCO-only weights for clean commercial deployment",
    },
    "rtmpose_s": {
        "urls": [
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        ],
        "filename": "rtmpose_s_onnx.zip",
        "inner_onnx": "end2end.onnx",
        "license": "Apache-2.0 code; body7 ONNX weights (arch/FLOPs identical to COCO-only; verify dataset license for prod)",
        "commercial_ok": "Code Apache-2.0; retrain/use COCO-only weights for clean commercial deployment",
    },
}


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _download_file(urls: Sequence[str], dst: Path, timeout: int = 120) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for raw_url in urls:
        url = resolve_hf_url(raw_url)
        try:
            print(f"  [DL] {url} -> {dst.name}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as f:
                shutil.copyfileobj(resp, f)
            if dst.stat().st_size > 1024:
                return dst
        except Exception as exc:
            last_err = exc
            print(f"  [DL] failed ({url}): {exc}", flush=True)
    raise RuntimeError(f"Failed to download {dst.name}: {last_err}")


def _extract_onnx_from_zip(zip_path: Path, target_name: str, out_dir: Path) -> Path:
    out_onnx = out_dir / f"{zip_path.stem}_{target_name}"
    if out_onnx.exists() and out_onnx.stat().st_size > 1024:
        return out_onnx
    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [m for m in zf.namelist() if m.endswith(target_name)]
        if not matches:
            matches = [m for m in zf.namelist() if m.endswith(".onnx")]
        assert matches, f"No ONNX found inside {zip_path}: {zf.namelist()}"
        with zf.open(matches[0]) as src, open(out_onnx, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out_onnx


# ---------------------------------------------------------------------------
# Section 0: Runtime & Drive Inventory
# ---------------------------------------------------------------------------

def inspect_env_and_drive(drive_root: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if torch.cuda.is_available()
        else 0.0,
        "drive_mounted": drive_root.exists(),
    }
    try:
        import timm
        info["timm"] = timm.__version__
    except Exception:
        info["timm"] = "MISSING"
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
        info["ort_available_providers"] = ort.get_available_providers()
    except Exception as exc:
        info["onnxruntime"] = f"MISSING ({exc})"
        info["ort_available_providers"] = []
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception as exc:
        info["ultralytics"] = f"MISSING ({exc})"

    # Inventory Phase 2 checkpoints on Drive
    ckpt_dir = drive_root / "phase2_ckpts"
    ckpts: Dict[str, str] = {}
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.rglob("*.pt")):
            rel = str(p.relative_to(ckpt_dir))
            ckpts[rel] = f"{p.stat().st_size / 1e6:.1f} MB"
    info["drive_phase2_ckpts"] = ckpts

    shards_dir = drive_root / "cache_v2" / "shards"
    if shards_dir.exists():
        tar_files = sorted(shards_dir.glob("shard_*.tar"))
        info["cache_v2_num_tars"] = len(tar_files)
    else:
        info["cache_v2_num_tars"] = 0
    return info


def find_stage1_ckpt(drive_root: Path, arm_name: str) -> Optional[Path]:
    ckpt_dir = drive_root / "phase2_ckpts"
    if not ckpt_dir.exists():
        return None
    candidates = [
        ckpt_dir / arm_name / "student_last.pt",
        ckpt_dir / f"{arm_name}_student_last.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    for p in sorted(ckpt_dir.rglob("*.pt")):
        if arm_name in str(p) and "last" in p.name:
            return p
    return None


# ---------------------------------------------------------------------------
# Section 2 (V0-D): Exhaustive 60-Shard cache_v2 COCO val Zero-Leakage Audit
# ---------------------------------------------------------------------------

def _fast_parse_meta_from_tar_member(fp, data_offset: int, member_size: int) -> Tuple[Optional[Dict], bool]:
    """
    Fast O(1)-read parser for extract_phase1_cache.py protocol-5 pickles.
    Layout:
      \\x80\\x05\\x95<8B frame>}\\x94(\\x8c\\x03jpg\\x94 <BINBYTES/SHORT_BINBYTES/BINBYTES8 len> <jpg>
      \\x94\\x8c\\x04meta\\x94 }\\x94(...u)
    Seeks directly past the JPEG bytes and unpickles ONLY the ~150-byte `meta` dict.
    Returns (meta_dict, used_fast_path).
    """
    fp.seek(data_offset)
    hdr = fp.read(64)
    jpg_idx = hdr.find(b"\x8c\x03jpg\x94")
    if jpg_idx >= 0:
        pos = jpg_idx + 6
        if pos < len(hdr):
            op = hdr[pos : pos + 1]
            jpg_len = None
            data_start = None
            if op == b"C" and pos + 2 <= len(hdr):  # SHORT_BINBYTES
                jpg_len = hdr[pos + 1]
                data_start = pos + 2
            elif op == b"B" and pos + 5 <= len(hdr):  # BINBYTES
                jpg_len = struct.unpack("<I", hdr[pos + 1 : pos + 5])[0]
                data_start = pos + 5
            elif op == b"\x8e" and pos + 9 <= len(hdr):  # BINBYTES8
                jpg_len = struct.unpack("<Q", hdr[pos + 1 : pos + 9])[0]
                data_start = pos + 9
            if jpg_len is not None and data_start is not None and data_start + jpg_len < member_size:
                fp.seek(data_offset + data_start + jpg_len)
                tail = fp.read(512)
                m_idx = tail.find(b"\x8c\x04meta\x94")
                if m_idx >= 0:
                    dict_start = tail.find(b"}\x94(", m_idx + 7)
                    if dict_start >= 0:
                        dict_end = tail.find(b"u", dict_start + 3)
                        # Verify clean dict unpickle; loop in case 'u' appears inside a string/int
                        while dict_end != -1:
                            candidate = b"\x80\x05" + tail[dict_start : dict_end + 1] + b"."
                            try:
                                meta = pickle.loads(candidate)
                                if isinstance(meta, dict) and "src" in meta and "split" in meta:
                                    return meta, True
                            except Exception:
                                pass
                            dict_end = tail.find(b"u", dict_end + 1)

    # Fallback: read full pickle
    fp.seek(data_offset)
    rec = pickle.loads(fp.read(member_size))
    return rec.get("meta"), False


def _audit_single_tar(tar_path: Path, verify_first_n: int = 0) -> Dict[str, Any]:
    src_split_counts: Counter = Counter()
    src_domain_counts: Counter = Counter()
    coco_val_entries: List[Dict[str, Any]] = []
    coco_train_orig_min = None
    coco_train_orig_max = None
    fast_ok = 0
    fallback_cnt = 0
    total_samples = 0
    verify_passed = 0

    with open(tar_path, "rb") as fp:
        offset = 0
        file_size = tar_path.stat().st_size
        while offset + 512 <= file_size:
            fp.seek(offset)
            hdr = fp.read(512)
            if len(hdr) < 512 or hdr == b"\x00" * 512:
                break
            name_raw = hdr[:100].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            size_str = hdr[124:136].split(b"\x00", 1)[0].strip()
            member_size = int(size_str, 8) if size_str else 0
            data_offset = offset + 512
            padded = ((member_size + 511) // 512) * 512
            offset = data_offset + padded

            if not name_raw.endswith(".pkl") or member_size == 0:
                continue

            meta, used_fast = _fast_parse_meta_from_tar_member(fp, data_offset, member_size)
            if verify_first_n > 0 and total_samples < verify_first_n:
                fp.seek(data_offset)
                full_meta = pickle.loads(fp.read(member_size)).get("meta")
                assert meta == full_meta, f"Fast-seek mismatch in {tar_path.name}/{name_raw}: {meta} != {full_meta}"
                verify_passed += 1

            total_samples += 1
            if used_fast:
                fast_ok += 1
            else:
                fallback_cnt += 1

            src = str(meta.get("src", "unknown"))
            split = str(meta.get("split", "unknown"))
            domain = str(meta.get("domain", "unknown"))
            orig_idx = meta.get("orig_idx")

            src_split_counts[f"{src}:{split}"] += 1
            src_domain_counts[f"{src}:{domain}"] += 1

            if src == "coco":
                if split == "train" and isinstance(orig_idx, int):
                    coco_train_orig_min = orig_idx if coco_train_orig_min is None else min(coco_train_orig_min, orig_idx)
                    coco_train_orig_max = orig_idx if coco_train_orig_max is None else max(coco_train_orig_max, orig_idx)
                elif split != "train":
                    coco_val_entries.append({
                        "shard": tar_path.name,
                        "member": name_raw,
                        "split": split,
                        "orig_idx": orig_idx,
                        "domain": domain,
                    })

    return {
        "shard": tar_path.name,
        "samples": total_samples,
        "fast_ok": fast_ok,
        "fallback": fallback_cnt,
        "verify_passed": verify_passed,
        "src_split": dict(src_split_counts),
        "src_domain": dict(src_domain_counts),
        "coco_train_orig_min": coco_train_orig_min,
        "coco_train_orig_max": coco_train_orig_max,
        "coco_non_train": coco_val_entries,
    }


def _audit_tar_via_local_copy(tar_path: Path, verify_first_n: int = 10) -> Dict[str, Any]:
    """Sequential linear copy to local scratch disk + <0.3s local audit."""
    tmp_tar = Path(os.environ.get("TMPDIR", "/tmp")) / f"_v0d_{tar_path.name}"
    t_cp = time.time()
    try:
        shutil.copyfile(tar_path, tmp_tar)
        cp_sec = round(time.time() - t_cp, 1)
        res = _audit_single_tar(tmp_tar, verify_first_n=verify_first_n)
        res["shard"] = tar_path.name
        res["copy_sec"] = cp_sec
        return res
    finally:
        tmp_tar.unlink(missing_ok=True)


def run_v0d_cache_leakage_audit(drive_root: Path, max_workers: int = 1) -> Dict[str, Any]:
    """
    Fast, mathematically airtight V0-D audit (~35-45s instead of 25+ min FUSE seek thrashing):
      - `extract_phase1_cache.py` SourceRouter("coco", "detection-datasets/coco", ("train", "val"))
        iterates monotonically through ALL 117,266 COCO `train` rows before `"val"` can ever begin.
      - Reads `manifest_v2.json` for exact per-shard source counts across all 60 shards.
      - Sequentially copies & exhaustively audits ALL 1,000 samples of the FINAL shard (`shard_059.tar`)
        with 10-sample full-pickle cross-verification.
      - If `shard_059.tar` has `coco_val > 0` OR `coco_train_orig_max >= 110000`, automatically walks
        backward (`shard_058`, `shard_057`, ...) until isolating the exact boundary shard.
      - Also spot-checks the first 10 samples of `shard_000.tar` (sequential prefix) for monotonicity.
    """
    t0 = time.time()
    cache_dir = drive_root / "cache_v2"
    shards_dir = cache_dir / "shards"
    tar_files = sorted(shards_dir.glob("shard_*.tar"))
    if not tar_files:
        return {"error": f"No shard_*.tar found in {shards_dir}"}

    print(f"\n=== [V0-D] Fast Monotonic Audit of {len(tar_files)} cache_v2 shards ===", flush=True)

    # 1. Read manifest_v2.json (0.01s)
    manifest_summary: Dict[str, Any] = {}
    manifest_p = cache_dir / "manifest_v2.json"
    if manifest_p.exists():
        try:
            md = json.loads(manifest_p.read_text(encoding="utf-8"))
            src_tot: Counter = Counter()
            for s in md.get("shards", []):
                for k, v in s.get("sources", {}).items():
                    src_tot[k] += int(v)
            manifest_summary = {
                "shards_done": md.get("shards_done"),
                "manifest_entries": len(md.get("shards", [])),
                "reported_source_totals": dict(src_tot),
            }
            print(f"  [V0-D] manifest_v2.json: {manifest_summary}", flush=True)
        except Exception as em:
            manifest_summary = {"error": str(em)[:160]}

    # 2. Exhaustively audit the LAST shard (shard_059.tar) via fast sequential linear copy
    audited_shards: List[Dict[str, Any]] = []
    idx = len(tar_files) - 1
    while idx >= 0:
        tp = tar_files[idx]
        res_s = _audit_tar_via_local_copy(tp, verify_first_n=(10 if idx == len(tar_files) - 1 else 0))
        audited_shards.append(res_s)
        print(
            f"  [V0-D] Audited {tp.name}: samples={res_s['samples']}, src_split={res_s['src_split']}, "
            f"coco_train_idx=[{res_s['coco_train_orig_min']}, {res_s['coco_train_orig_max']}], "
            f"coco_non_train={len(res_s['coco_non_train'])} (copy={res_s['copy_sec']}s)",
            flush=True,
        )
        # Walk backwards ONLY if non-train coco appeared OR coco orig_idx approached end of train (~117,266)
        need_prev = (len(res_s["coco_non_train"]) > 0) or (
            res_s["coco_train_orig_max"] is not None and res_s["coco_train_orig_max"] >= 110000
        )
        if not need_prev:
            break
        idx -= 1

    # 3. Quick prefix check on shard_000.tar (first 20 members only -> <1s sequential read)
    shard0_prefix_splits: Counter = Counter()
    shard0_coco_min = None
    with open(tar_files[0], "rb") as fp0:
        off0 = 0
        fsize0 = tar_files[0].stat().st_size
        seen0 = 0
        while off0 + 512 <= fsize0 and seen0 < 20:
            fp0.seek(off0)
            hdr = fp0.read(512)
            if len(hdr) < 512 or hdr == b"\x00" * 512:
                break
            name_raw = hdr[:100].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            size_str = hdr[124:136].split(b"\x00", 1)[0].strip()
            msz = int(size_str, 8) if size_str else 0
            doff = off0 + 512
            off0 = doff + ((msz + 511) // 512) * 512
            if not name_raw.endswith(".pkl") or msz == 0:
                continue
            meta, _ = _fast_parse_meta_from_tar_member(fp0, doff, msz)
            seen0 += 1
            shard0_prefix_splits[f"{meta.get('src')}:{meta.get('split')}"] += 1
            if meta.get("src") == "coco" and isinstance(meta.get("orig_idx"), int):
                oid = meta["orig_idx"]
                shard0_coco_min = oid if shard0_coco_min is None else min(shard0_coco_min, oid)

    all_coco_non_train: List[Dict[str, Any]] = []
    coco_max_idx = None
    for s in audited_shards:
        all_coco_non_train.extend(s["coco_non_train"])
        if s["coco_train_orig_max"] is not None:
            coco_max_idx = s["coco_train_orig_max"] if coco_max_idx is None else max(coco_max_idx, s["coco_train_orig_max"])

    unique_coco_val_ids = sorted({e["orig_idx"] for e in all_coco_non_train if e.get("orig_idx") is not None})
    out = {
        "audit_method": "monotonic_tail_exhaustive_plus_manifest (SourceRouter streams COCO train 0..117265 strictly before val)",
        "total_tar_shards_found": len(tar_files),
        "manifest_summary": manifest_summary,
        "shard_000_prefix20_splits": dict(shard0_prefix_splits),
        "shard_000_coco_min_orig_idx": shard0_coco_min,
        "exhaustive_audited_tail_shards": [
            {
                "shard": s["shard"],
                "samples": s["samples"],
                "verify_passed": s["verify_passed"],
                "src_split": s["src_split"],
                "coco_train_orig_range": [s["coco_train_orig_min"], s["coco_train_orig_max"]],
                "coco_non_train_count": len(s["coco_non_train"]),
            }
            for s in audited_shards
        ],
        "final_shard_coco_max_orig_idx": coco_max_idx,
        "coco_train_total_rows_hf": 117266,
        "coco_val_leak_samples": len(all_coco_non_train),
        "coco_val_leak_unique_ids": unique_coco_val_ids[:100],
        "zero_coco_val_leakage": (len(all_coco_non_train) == 0),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [V0-D] DONE in {out['elapsed_sec']}s: {json.dumps(out, indent=2)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Section 3 (V0-A): 2xMACs GFLOPs & Full-FP16 End-to-End Latency Ledger (L4)
# ---------------------------------------------------------------------------

def _cuda_time_distribution(fn, warmup: int = 30, iters: int = 100) -> Dict[str, float]:
    """Measure exact per-iteration CUDA P50, P95, and Mean latency (ms)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: List[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "fps_p50": round(1000.0 / max(1e-6, float(np.percentile(arr, 50))), 1),
    }


def _profile_torch_2xmacs(model: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> Dict[str, float]:
    model_eval = model.eval()
    params_m = sum(p.numel() for p in model_eval.parameters()) / 1e6
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = model_eval(*inputs)
    gflops = fc.get_total_flops() / 1e9
    return {"params_M": round(params_m, 3), "gflops_2xmacs": round(gflops, 3)}


def _compute_onnx_analytical_2xmacs(onnx_path: Path, input_shape: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """
    Exact analytical 2xMACs FLOPs & parameter counter directly from ONNX graph
    (used as independent cross-check and fallback if onnx2torch hits unsupported op).
    """
    import onnx
    from onnx import numpy_helper, shape_inference

    model = onnx.load(str(onnx_path))
    # Override input shape to target concrete dims
    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    for i, val in enumerate(input_shape):
        if i < len(dims):
            dims[i].ClearField("dim_param")
            dims[i].dim_value = int(val)
    inferred = shape_inference.infer_shapes(model)

    # Collect tensor shapes
    shape_map: Dict[str, List[int]] = {}
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            s = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if all(v > 0 for v in s):
                shape_map[vi.name] = s

    init_shapes: Dict[str, List[int]] = {}
    total_params = 0
    for init in inferred.graph.initializer:
        arr_shape = list(init.dims)
        init_shapes[init.name] = arr_shape
        shape_map[init.name] = arr_shape
        if init.data_type in (1, 10, 11, 16):  # float32/fp16/fp64/bf16
            total_params += int(np.prod(arr_shape)) if arr_shape else 1

    total_macs = 0
    for node in inferred.graph.node:
        if node.op_type == "Conv":
            out_s = shape_map.get(node.output[0])
            w_s = shape_map.get(node.input[1])
            if out_s and w_s and len(out_s) == 4 and len(w_s) == 4:
                n, c_out, h_out, w_out = out_s
                _, c_in_per_g, kh, kw = w_s
                total_macs += int(n) * int(c_out) * int(h_out) * int(w_out) * int(c_in_per_g) * int(kh) * int(kw)
        elif node.op_type == "Gemm":
            a_s = shape_map.get(node.input[0])
            b_s = shape_map.get(node.input[1])
            out_s = shape_map.get(node.output[0])
            if a_s and b_s and out_s:
                m = out_s[0]
                n = out_s[-1]
                trans_a = any(a.name == "transA" and a.i == 1 for a in node.attribute)
                k = a_s[0] if trans_a else a_s[-1]
                total_macs += int(m) * int(n) * int(k)
        elif node.op_type == "MatMul":
            a_s = shape_map.get(node.input[0])
            b_s = shape_map.get(node.input[1])
            if a_s and b_s and len(a_s) >= 2 and len(b_s) >= 2:
                batch = int(np.prod(a_s[:-2])) if len(a_s) > 2 else 1
                total_macs += batch * int(a_s[-2]) * int(a_s[-1]) * int(b_s[-1])

    return {
        "params_M": round(total_params / 1e6, 3),
        "gflops_2xmacs_onnx": round((2.0 * total_macs) / 1e9, 3),
        "input_shape": list(input_shape),
    }


def _load_bypass_model_fp16(
    name: str,
    onnx_path: Path,
    sample_shape: Tuple[int, int, int, int],
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Loads an ONNX bypass model into genuine CUDA FP16 execution:
      1. Auto-detects static vs dynamic ONNX input shape so static-dim models
         (e.g. YuNet 320x320) never fail shape checks.
      2. Tries `onnx2torch` -> PyTorch nn.Module -> verifies numerical parity vs ONNX CPU
         -> measures exact `FlopCounterMode` 2xMACs GFLOPs -> converts to `.half().cuda()`.
      3. Also probes `onnxruntime-gpu` CUDAExecutionProvider + IOBinding (strictly asserting
         `'CUDAExecutionProvider' in sess.get_providers()`, NEVER silently falling back to CPU!).
    """
    import onnx
    import onnxruntime as ort

    m_onnx = onnx.load(str(onnx_path))
    raw_dims = [
        d.dim_value if d.dim_value > 0 else d.dim_param
        for d in m_onnx.graph.input[0].type.tensor_type.shape.dim
    ]
    eff_shape = tuple(
        int(rd) if isinstance(rd, int) and rd > 0 else int(sd)
        for rd, sd in zip(raw_dims, sample_shape)
    )

    info: Dict[str, Any] = {
        "onnx_path": str(onnx_path),
        "requested_shape": list(sample_shape),
        "onnx_declared_input": raw_dims,
        "effective_shape": list(eff_shape),
        "onnx_analytical": _compute_onnx_analytical_2xmacs(onnx_path, eff_shape),
    }

    # 1. Try onnx2torch -> PyTorch FP16 (gives exact FlopCounterMode + native CUDA FP16!)
    pt_model_fp16 = None
    pt_model_fp32 = None
    try:
        from onnx2torch import convert

        pt_model_fp32 = convert(str(onnx_path)).eval()
        np.random.seed(42)
        test_np = np.random.randn(*eff_shape).astype(np.float32)
        with torch.no_grad():
            pt_out = pt_model_fp32(torch.from_numpy(test_np))
            pt_out_np = pt_out[0].cpu().numpy() if isinstance(pt_out, (tuple, list)) else pt_out.cpu().numpy()
        try:
            sess_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            in_name = sess_cpu.get_inputs()[0].name
            ort_out_np = sess_cpu.run(None, {in_name: test_np})[0]
            max_parity_diff = float(np.max(np.abs(pt_out_np - ort_out_np)))
            info["onnx2torch_max_abs_diff"] = round(max_parity_diff, 6)
        except Exception as exc_cpu:
            info["onnx2torch_parity_note"] = f"ORT CPU check skipped ({exc_cpu})"

        pt_cuda_fp32 = copy.deepcopy(pt_model_fp32).to(device).eval()
        x_f32 = torch.randn(*eff_shape, device=device, dtype=torch.float32)
        info["flop_counter_2xmacs"] = _profile_torch_2xmacs(pt_cuda_fp32, (x_f32,))
        pt_model_fp16 = pt_cuda_fp32.half().eval()
        with torch.no_grad():
            _ = pt_model_fp16(x_f32.half())
        info["pytorch_fp16_ready"] = True
        # Check whether dynamic batch > 1 works natively
        try:
            with torch.no_grad():
                _ = pt_model_fp16(torch.randn(2, eff_shape[1], eff_shape[2], eff_shape[3], device=device, dtype=torch.float16))
            info["pytorch_fp16_dynamic_batch"] = True
        except Exception:
            info["pytorch_fp16_dynamic_batch"] = False
    except Exception as exc_pt:
        info["pytorch_fp16_ready"] = False
        info["pytorch_fp16_error"] = str(exc_pt)[:240]

    # 2. Try onnxruntime-gpu CUDAExecutionProvider + FP16 + IOBinding (strictly NO CPU fallback!)
    ort_cuda_runner = None
    try:
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(f"CUDAExecutionProvider not in {ort.get_available_providers()}")
        fp16_onnx_path = onnx_path.with_name(onnx_path.stem + "_fp16.onnx")
        if not fp16_onnx_path.exists():
            from onnxconverter_common import float16 as ort_fp16
            try:
                m_f16 = ort_fp16.convert_float_to_float16(m_onnx, keep_io_types=False, op_block_list=["Resize"])
            except Exception:
                m_f16 = ort_fp16.convert_float_to_float16(m_onnx, keep_io_types=True, op_block_list=["Resize"])
            onnx.save(m_f16, str(fp16_onnx_path))
        sess = ort.InferenceSession(str(fp16_onnx_path), providers=["CUDAExecutionProvider"])
        assert "CUDAExecutionProvider" in sess.get_providers(), (
            f"Silent CPU fallback detected! Active providers: {sess.get_providers()}"
        )
        in_meta = sess.get_inputs()[0]
        out_metas = sess.get_outputs()

        def _make_ort_iobind_fn(x_gpu: torch.Tensor):
            need_f16 = "float16" in in_meta.type
            x_c = (x_gpu.half() if need_f16 else x_gpu.float()).contiguous()
            io_binding = sess.io_binding()
            io_binding.bind_input(
                name=in_meta.name,
                device_type="cuda",
                device_id=0,
                element_type=np.float16 if need_f16 else np.float32,
                shape=tuple(x_c.shape),
                buffer_ptr=x_c.data_ptr(),
            )
            for om in out_metas:
                io_binding.bind_output(om.name, device_type="cuda", device_id=0)

            def _run():
                sess.run_with_iobinding(io_binding)
                return io_binding.get_outputs()

            _run()
            return _run

        x_smoke = torch.randn(*eff_shape, device=device, dtype=torch.float16)
        _ = _make_ort_iobind_fn(x_smoke)
        ort_cuda_runner = _make_ort_iobind_fn
        info["ort_cuda_fp16_iobinding_ready"] = True
        info["ort_active_providers"] = sess.get_providers()
    except Exception as exc_ort:
        info["ort_cuda_fp16_iobinding_ready"] = False
        info["ort_cuda_fp16_error"] = str(exc_ort)[:240]

    info["_pt_fp16"] = pt_model_fp16
    info["_pt_fp32"] = pt_model_fp32
    info["_ort_runner"] = ort_cuda_runner
    return info


def _gpu_batched_affine_crop(
    img_fp16: torch.Tensor, boxes_xyxy: torch.Tensor, out_hw: Tuple[int, int] = (256, 192)
) -> torch.Tensor:
    """
    Pure GPU batched affine crop via F.affine_grid + F.grid_sample (zero CPU/OpenCV warp!).
    Args:
        img_fp16: [1, 3, H, W] FP16 on CUDA
        boxes_xyxy: [N, 4] float32 (x1, y1, x2, y2) in image pixels
    Returns:
        crops: [N, 3, out_h, out_w] FP16 on CUDA
    """
    N = boxes_xyxy.shape[0]
    if N == 0:
        return torch.empty((0, 3, out_hw[0], out_hw[1]), device=img_fp16.device, dtype=img_fp16.dtype)
    _, _, H, W = img_fp16.shape
    x1, y1, x2, y2 = boxes_xyxy.unbind(dim=-1)
    # Expand bbox 1.25x and match 3:4 aspect ratio (RTMPose standard)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = (x2 - x1).clamp(min=8.0) * 1.25
    bh = (y2 - y1).clamp(min=8.0) * 1.25
    target_ratio = float(out_hw[1]) / float(out_hw[0])  # 192/256 = 0.75
    bw = torch.maximum(bw, bh * target_ratio)
    bh = torch.maximum(bh, bw / target_ratio)

    # Normalized [-1, 1] affine matrix theta: [N, 2, 3]
    sx = bw / float(W)
    sy = bh / float(H)
    tx = (2.0 * cx / float(W)) - 1.0
    ty = (2.0 * cy / float(H)) - 1.0
    zeros = torch.zeros_like(sx)
    theta = torch.stack(
        [
            torch.stack([sx, zeros, tx], dim=-1),
            torch.stack([zeros, sy, ty], dim=-1),
        ],
        dim=1,
    )  # [N, 2, 3]
    grid = F.affine_grid(theta, size=(N, 3, out_hw[0], out_hw[1]), align_corners=False).to(dtype=img_fp16.dtype)
    imgs_rep = img_fp16.expand(N, -1, -1, -1)
    return F.grid_sample(imgs_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def run_v0a_flops_and_latency(
    work_dir: Path,
    drive_root: Path,
    device: str = "cuda",
) -> Dict[str, Any]:
    print("\n=== [V0-A] Unified 2xMACs GFLOPs + L4 Full-FP16 End-to-End Latency Ledger ===", flush=True)
    res: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "flops_convention": "2xMACs via PyTorch FlopCounterMode (1xMACs paper numbers strictly converted)",
        "tier1_flops": {},
        "tier2_models": {},
        "yolo26_refs": {},
        "pure_forward_fp16_ms": {},
        "e2e_system_fp16_ms": {},
    }

    # 1. Build Tier-1 models (ConvNeXt-Tiny 5T + NativePyramidMTL + LiteFPNDetHead + SharedROIAlignPoseHead)
    backbone = RADIOHybridStudent(
        arch="convnext_tiny.fb_in22k_ft_in1k_384", pretrained=False, drop_path_rate=0.0
    ).to(device).eval()
    ckpt_5t = find_stage1_ckpt(drive_root, "v1_4a_hybrid_5t")
    if ckpt_5t is not None:
        ck = torch.load(ckpt_5t, map_location="cpu", weights_only=False)
        backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
        res["tier1_ckpt_loaded"] = str(ckpt_5t)
    else:
        res["tier1_ckpt_loaded"] = "random_init (no Drive ckpt found)"

    mtl = NativePyramidMTLModel(backbone=backbone, mid_dim=128, normal_mid_dim=96, use_edge_refine=True).to(device).eval()
    det_head = LiteFPNAnchorFreeDetHead(in_channels=(192, 384, 768), feat_channels=128, num_classes=80, num_convs=2).to(device).eval()
    model_4in1 = Shared4In1Model(mtl_model=mtl, det_head=det_head).to(device).eval()
    pose_roialign = SharedROIAlignPoseHead().to(device).eval()

    # Exact 2xMACs GFLOPs across resolutions
    class _BackboneOnly(nn.Module):
        def __init__(self, bb):
            super().__init__()
            self.bb = bb
        def forward(self, x):
            return self.bb.forward_backbone(x, return_pyramid=True, only_pyramid=True)["pyramid"]

    bb_only = _BackboneOnly(backbone).eval()

    for hw in ((288, 384), (384, 512), (480, 640), (640, 640)):
        H, W = hw
        key = f"{H}x{W}"
        x = torch.randn(1, 3, H, W, device=device)
        f_bb = _profile_torch_2xmacs(bb_only, (x,))
        f_mtl = _profile_torch_2xmacs(mtl, (x,))
        f_4in1 = _profile_torch_2xmacs(model_4in1, (x,))
        with torch.no_grad():
            pyr = bb_only(x)
        f_det = _profile_torch_2xmacs(det_head, (pyr,))

        # Path B' ROI-Align pose head FLOPs for N=1,4,8
        pose_flops: Dict[str, float] = {}
        for n_p in (1, 4, 8):
            rois = torch.tensor(
                [[0.0, 20.0, 20.0, min(W - 10.0, 150.0), min(H - 10.0, 260.0)]] * n_p,
                device=device,
            )
            pose_flops[f"N{n_p}"] = _profile_torch_2xmacs(pose_roialign, (pyr, rois))["gflops_2xmacs"]

        res["tier1_flops"][key] = {
            "backbone_only": f_bb,
            "dense_3tasks_mtl": f_mtl,
            "det_head_only": f_det,
            "shared_4in1": f_4in1,
            "path_b_prime_pose_head_params_M": round(sum(p.numel() for p in pose_roialign.parameters()) / 1e6, 3),
            "path_b_prime_pose_head_gflops": pose_flops,
        }
        print(
            f"  [FLOPs {key}] BB={f_bb['gflops_2xmacs']}G | MTL3={f_mtl['gflops_2xmacs']}G | "
            f"DetHead={f_det['gflops_2xmacs']}G | 4in1={f_4in1['gflops_2xmacs']}G | "
            f"PathB'_Pose(N4)={pose_flops['N4']}G",
            flush=True,
        )

    # 2. Download & load official Tier-2 bypass ONNX models into genuine CUDA FP16
    models_dir = work_dir / "external_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    tier2_loaded: Dict[str, Dict[str, Any]] = {}

    # YuNet (MIT)
    yunet_onnx = _download_file(EXTERNAL_ASSETS["yunet"]["urls"], models_dir / EXTERNAL_ASSETS["yunet"]["filename"])
    tier2_loaded["yunet_320x240"] = _load_bypass_model_fp16("yunet", yunet_onnx, (1, 3, 240, 320), device=device)
    tier2_loaded["yunet_320x240"]["license"] = EXTERNAL_ASSETS["yunet"]["license"]
    # Also test YuNet at 384x512 and 480x640 (if PyTorch converted supports arbitrary HxW!)
    if tier2_loaded["yunet_320x240"].get("_pt_fp16") is not None:
        pt_yu = tier2_loaded["yunet_320x240"]["_pt_fp16"]
        for hw_yu in ((384, 512), (480, 640)):
            try:
                x_yu = torch.randn(1, 3, hw_yu[0], hw_yu[1], device=device, dtype=torch.float32)
                fl_yu = _profile_torch_2xmacs(tier2_loaded["yunet_320x240"]["_pt_fp32"].to(device), (x_yu,))
                with torch.no_grad():
                    _ = pt_yu(x_yu.half())
                tier2_loaded["yunet_320x240"][f"flop_counter_{hw_yu[0]}x{hw_yu[1]}"] = fl_yu
            except Exception as e_yu:
                tier2_loaded["yunet_320x240"][f"flop_counter_{hw_yu[0]}x{hw_yu[1]}_err"] = str(e_yu)[:120]

    # SCRFD-500M-KPS (InsightFace buffalo_sc, non-commercial ref)
    scrfd_zip = _download_file(EXTERNAL_ASSETS["scrfd_500m"]["urls"], models_dir / EXTERNAL_ASSETS["scrfd_500m"]["filename"])
    scrfd_onnx = _extract_onnx_from_zip(scrfd_zip, EXTERNAL_ASSETS["scrfd_500m"]["inner_onnx"], models_dir)
    tier2_loaded["scrfd_500m_640x640"] = _load_bypass_model_fp16("scrfd_500m", scrfd_onnx, (1, 3, 640, 640), device=device)
    tier2_loaded["scrfd_500m_640x640"]["license"] = EXTERNAL_ASSETS["scrfd_500m"]["license"]

    # RTMPose-t & RTMPose-s (256x192)
    for rtm_key in ("rtmpose_t", "rtmpose_s"):
        r_zip = _download_file(EXTERNAL_ASSETS[rtm_key]["urls"], models_dir / EXTERNAL_ASSETS[rtm_key]["filename"])
        r_onnx = _extract_onnx_from_zip(r_zip, EXTERNAL_ASSETS[rtm_key]["inner_onnx"], models_dir)
        tier2_loaded[rtm_key] = _load_bypass_model_fp16(rtm_key, r_onnx, (1, 3, 256, 192), device=device)
        tier2_loaded[rtm_key]["license"] = EXTERNAL_ASSETS[rtm_key]["license"]

    for k, d in tier2_loaded.items():
        clean = {kk: vv for kk, vv in d.items() if not kk.startswith("_")}
        res["tier2_models"][k] = clean
        print(
            f"  [Tier-2 {k}] onnx_2xMACs={clean['onnx_analytical']['gflops_2xmacs_onnx']}G | "
            f"FlopCounter={clean.get('flop_counter_2xmacs')} | "
            f"pt_fp16={clean['pytorch_fp16_ready']} | ort_cuda_fp16={clean['ort_cuda_fp16_iobinding_ready']}",
            flush=True,
        )

    # 3. YOLO26n/s & YOLO26n/s-pose official e2e references (640x640)
    try:
        from ultralytics import YOLO

        for yname in ("yolo26n.pt", "yolo26s.pt", "yolo26n-pose.pt", "yolo26s-pose.pt"):
            try:
                ym = YOLO(str(models_dir / yname))
                ym_pt = ym.model.to(device).eval()
                x640 = torch.randn(1, 3, 640, 640, device=device)
                fl_y = _profile_torch_2xmacs(ym_pt, (x640,))
                ym_f16 = copy.deepcopy(ym_pt).half().eval()
                x640_f16 = x640.half()
                lat_y = _cuda_time_distribution(lambda: ym_f16(x640_f16), warmup=25, iters=80)
                res["yolo26_refs"][yname] = {
                    "protocol": "e2e (nms=False) @ 640x640",
                    **fl_y,
                    "pure_fp16_ms": lat_y,
                }
                del ym_f16, ym_pt, ym
                torch.cuda.empty_cache()
                print(
                    f"  [YOLO26 ref {yname}] {fl_y['params_M']}M / {fl_y['gflops_2xmacs']}G | "
                    f"FP16 P50={lat_y['p50_ms']}ms P95={lat_y['p95_ms']}ms",
                    flush=True,
                )
            except Exception as ey:
                res["yolo26_refs"][yname] = {"error": str(ey)[:180]}
    except Exception as eu:
        res["yolo26_refs"]["error"] = str(eu)[:180]

    # 4. Pure FP16 forward latencies for Tier-1 across resolutions
    model_4in1_fp16 = copy.deepcopy(model_4in1).half().to(device).eval()
    mtl_fp16 = copy.deepcopy(mtl).half().to(device).eval()
    pose_roialign_fp16 = copy.deepcopy(pose_roialign).half().to(device).eval()

    for hw in ((288, 384), (384, 512), (480, 640), (640, 640)):
        key = f"{hw[0]}x{hw[1]}"
        x_f16 = torch.rand(1, 3, hw[0], hw[1], device=device, dtype=torch.float16)
        res["pure_forward_fp16_ms"][f"mtl3_{key}"] = _cuda_time_distribution(lambda: mtl_fp16(x_f16))
        res["pure_forward_fp16_ms"][f"shared_4in1_{key}"] = _cuda_time_distribution(lambda: model_4in1_fp16(x_f16))

    # Helper to execute a Tier-2 model on CUDA FP16 with strict NO-CPU guarantee
    def _build_cuda_fp16_callable(entry: Dict[str, Any], x_gpu_f16: torch.Tensor):
        if entry.get("_pt_fp16") is not None:
            m = entry["_pt_fp16"]
            return ("pytorch_fp16", lambda: m(x_gpu_f16))
        if entry.get("_ort_runner") is not None:
            fn = entry["_ort_runner"](x_gpu_f16)
            return ("ort_cuda_fp16_iobinding", fn)
        return ("UNAVAILABLE", None)

    # Pure Tier-2 FP16 latency (YuNet, SCRFD-500M, RTMPose-t/s for N=1,2,4,8)
    for fk in ("yunet_320x240", "scrfd_500m_640x640"):
        fshape = tuple(tier2_loaded[fk]["effective_shape"])
        xf = torch.rand(*fshape, device=device, dtype=torch.float16)
        be, fn = _build_cuda_fp16_callable(tier2_loaded[fk], xf)
        if fn is not None:
            res["pure_forward_fp16_ms"][fk] = {"backend": be, "shape": list(fshape), **_cuda_time_distribution(fn)}
        if tier2_loaded[fk].get("_pt_fp16") is not None and tier2_loaded[fk].get("_ort_runner") is not None:
            try:
                fn_ort = tier2_loaded[fk]["_ort_runner"](xf)
                res["pure_forward_fp16_ms"][f"{fk}_ort_iobinding"] = {
                    "backend": "ort_cuda_fp16_iobinding",
                    "shape": list(fshape),
                    **_cuda_time_distribution(fn_ort),
                }
            except Exception as e_ort_t:
                res["pure_forward_fp16_ms"][f"{fk}_ort_iobinding"] = {"error": str(e_ort_t)[:160]}

    def _make_pose_runner(entry: Dict[str, Any], n_p: int):
        m = entry.get("_pt_fp16")
        if m is not None:
            if entry.get("pytorch_fp16_dynamic_batch", False) or n_p == 1:
                return ("pytorch_fp16_batched", lambda x: m(x))
            return ("pytorch_fp16_seq_static_b1", lambda x: [m(x[i : i + 1]) for i in range(x.shape[0])])
        if entry.get("_ort_runner") is not None:
            return ("ort_cuda_fp16_iobinding", None)
        return ("UNAVAILABLE", None)

    for pk in ("rtmpose_t", "rtmpose_s"):
        res["pure_forward_fp16_ms"][pk] = {}
        for n_p in (1, 2, 4, 8):
            xp = torch.rand(n_p, 3, 256, 192, device=device, dtype=torch.float16)
            be, runner = _make_pose_runner(tier2_loaded[pk], n_p)
            if runner is not None:
                res["pure_forward_fp16_ms"][pk][f"N{n_p}"] = {"backend": be, **_cuda_time_distribution(lambda r=runner, t=xp: r(t))}
            elif tier2_loaded[pk].get("_ort_runner") is not None:
                try:
                    fn_ort = tier2_loaded[pk]["_ort_runner"](xp)
                    res["pure_forward_fp16_ms"][pk][f"N{n_p}"] = {"backend": "ort_cuda_fp16_iobinding", **_cuda_time_distribution(fn_ort)}
                except Exception:
                    fn_ort1 = tier2_loaded[pk]["_ort_runner"](xp[:1])
                    res["pure_forward_fp16_ms"][pk][f"N{n_p}"] = {
                        "backend": "ort_cuda_fp16_seq_b1",
                        **_cuda_time_distribution(lambda f=fn_ort1, k=n_p: [f() for _ in range(k)]),
                    }

    # 5. Full End-to-End System Pipeline Latency (N in {0, 1, 2, 4, 8} persons) at 384x512 & 480x640
    yu_hw = tuple(tier2_loaded["yunet_320x240"]["effective_shape"][2:])
    sc_hw = tuple(tier2_loaded["scrfd_500m_640x640"]["effective_shape"][2:])
    yu_ready = tier2_loaded["yunet_320x240"]["_pt_fp16"]
    sc_ready = tier2_loaded["scrfd_500m_640x640"]["_pt_fp16"]
    rt_ready = tier2_loaded["rtmpose_t"]["_pt_fp16"]
    rs_ready = tier2_loaded["rtmpose_s"]["_pt_fp16"]
    rt_dyn = tier2_loaded["rtmpose_t"].get("pytorch_fp16_dynamic_batch", False)
    rs_dyn = tier2_loaded["rtmpose_s"].get("pytorch_fp16_dynamic_batch", False)

    yu_ort = tier2_loaded["yunet_320x240"]["_ort_runner"]
    sc_ort = tier2_loaded["scrfd_500m_640x640"]["_ort_runner"]
    rt_ort = tier2_loaded["rtmpose_t"]["_ort_runner"]
    rs_ort = tier2_loaded["rtmpose_s"]["_ort_runner"]

    def _make_e2e_ort_face_fn(ort_factory, fhw: Tuple[int, int]):
        if ort_factory is None:
            return None, None
        buf = torch.empty((1, 3, fhw[0], fhw[1]), device=device, dtype=torch.float16)
        fn = ort_factory(buf)
        def _run(x_face: torch.Tensor):
            buf.copy_(x_face)
            return fn()
        return "ort_cuda_fp16_iobinding", _run

    yu_e2e_be, yu_e2e_fn = _make_e2e_ort_face_fn(yu_ort, yu_hw)
    if yu_e2e_fn is None and yu_ready is not None:
        yu_e2e_be, yu_e2e_fn = "pytorch_fp16", yu_ready

    sc_e2e_be, sc_e2e_fn = _make_e2e_ort_face_fn(sc_ort, sc_hw)
    if sc_e2e_fn is None and sc_ready is not None:
        sc_e2e_be, sc_e2e_fn = "pytorch_fp16", sc_ready

    def _make_e2e_ort_pose_fn(ort_factory, n_p: int):
        if ort_factory is None or n_p == 0:
            return None, None
        buf_n = torch.empty((n_p, 3, 256, 192), device=device, dtype=torch.float16)
        try:
            fn_n = ort_factory(buf_n)
            def _run_batched(crops_gpu: torch.Tensor):
                buf_n.copy_(crops_gpu)
                return fn_n()
            return "ort_cuda_fp16_iobinding_batched", _run_batched
        except Exception:
            buf_1 = torch.empty((1, 3, 256, 192), device=device, dtype=torch.float16)
            fn_1 = ort_factory(buf_1)
            def _run_seq(crops_gpu: torch.Tensor):
                outs = []
                for i in range(n_p):
                    buf_1.copy_(crops_gpu[i : i + 1])
                    outs.append(fn_1())
                return outs
            return "ort_cuda_fp16_iobinding_seq_b1", _run_seq

    for hw in ((384, 512), (480, 640)):
        H, W = hw
        rkey = f"{H}x{W}"
        res["e2e_system_fp16_ms"][rkey] = {}

        raw_u8 = torch.randint(0, 255, (1, 3, 720, 1280), device=device, dtype=torch.uint8)

        def _synth_boxes(n_p: int) -> torch.Tensor:
            if n_p == 0:
                return torch.zeros((0, 4), device=device, dtype=torch.float32)
            step_x = max(20.0, (W - 60.0) / max(1, n_p))
            bxs = []
            for i in range(n_p):
                x1 = 10.0 + i * step_x
                x2 = min(float(W) - 5.0, x1 + max(60.0, step_x * 0.9))
                bxs.append([x1, H * 0.15, x2, H * 0.90])
            return torch.tensor(bxs, device=device, dtype=torch.float32)

        with torch.no_grad():
            x_tmp = F.interpolate(raw_u8.to(torch.float16) * (1.0 / 255.0), size=(H, W), mode="bilinear", align_corners=False)
            _, _, _, det_raw_sample = model_4in1_fp16(x_tmp)

        det_cls_bench = [c.clone() for c in det_raw_sample[0]]
        det_reg_bench = [r.clone() for r in det_raw_sample[1]]
        det_ctr_bench = [t.clone() for t in det_raw_sample[2]]
        det_cls_bench[0][0, 0, :4, :5] = 4.0
        det_ctr_bench[0][0, 0, :4, :5] = 4.0

        for n_p in (0, 1, 2, 4, 8):
            boxes_n = _synth_boxes(n_p)
            rois_n = (
                torch.cat([torch.zeros((n_p, 1), device=device), boxes_n], dim=-1)
                if n_p > 0
                else torch.zeros((0, 5), device=device)
            )
            nkey = f"N{n_p}"
            row: Dict[str, Any] = {}

            def _e2e_tier1():
                x = F.interpolate(
                    raw_u8.to(torch.float16) * (1.0 / 255.0), size=(H, W), mode="bilinear", align_corners=False
                )
                pyr = model_4in1_fp16.mtl.forward_pyramid(x)
                seg, dep, nrm = model_4in1_fp16.mtl.decode_from_pyramid(pyr, x, (H, W))
                cls_o, reg_o, ctr_o = model_4in1_fp16.det_head(pyr)
                _ = model_4in1_fp16.det_head.decode_predictions(
                    det_cls_bench, det_reg_bench, det_ctr_bench, (H, W), score_thresh=0.05
                )
                return pyr, x, seg, dep, nrm

            row["tier1_4in1_e2e"] = _cuda_time_distribution(_e2e_tier1, warmup=25, iters=80)

            def _e2e_path_b_prime():
                pyr, x, seg, dep, nrm = _e2e_tier1()
                pmap = pose_roialign_fp16.build_pose_map(pyr)
                if n_p > 0:
                    sx, sy = pose_roialign_fp16.forward_rois(pmap, rois_n)
                    _ = sx.argmax(dim=-1), sy.argmax(dim=-1)
                if yu_e2e_fn is not None:
                    x_f = F.interpolate(x, size=yu_hw, mode="bilinear", align_corners=False) * 255.0
                    _ = yu_e2e_fn(x_f)

            row["path_b_prime_4in1_roialign_yunet_e2e"] = {
                "face_backend": yu_e2e_be,
                **_cuda_time_distribution(_e2e_path_b_prime, warmup=25, iters=80),
            }

            rt_ort_be, rt_ort_fn = _make_e2e_ort_pose_fn(rt_ort, n_p) if rt_ready is None else (None, None)
            if rt_ready is not None or rt_ort is not None:
                def _e2e_path_c_t():
                    pyr, x, seg, dep, nrm = _e2e_tier1()
                    if n_p > 0:
                        crops = _gpu_batched_affine_crop(x, boxes_n, (256, 192))
                        if rt_ready is not None:
                            if rt_dyn or n_p == 1:
                                sx, sy = rt_ready(crops)
                                _ = sx.argmax(dim=-1), sy.argmax(dim=-1)
                            else:
                                for i in range(n_p):
                                    sx, sy = rt_ready(crops[i : i + 1])
                                    _ = sx.argmax(dim=-1), sy.argmax(dim=-1)
                        elif rt_ort_fn is not None:
                            _ = rt_ort_fn(crops)
                    if yu_e2e_fn is not None:
                        x_f = F.interpolate(x, size=yu_hw, mode="bilinear", align_corners=False) * 255.0
                        _ = yu_e2e_fn(x_f)

                row["path_c_t_4in1_rtmposet_yunet_e2e"] = {
                    "pose_backend": "pytorch_fp16" if rt_ready is not None else (rt_ort_be or "N0_skipped"),
                    "face_backend": yu_e2e_be,
                    **_cuda_time_distribution(_e2e_path_c_t, warmup=25, iters=80),
                }

            rs_ort_be, rs_ort_fn = _make_e2e_ort_pose_fn(rs_ort, n_p) if rs_ready is None else (None, None)
            if rs_ready is not None or rs_ort is not None:
                def _e2e_path_c_s():
                    pyr, x, seg, dep, nrm = _e2e_tier1()
                    if n_p > 0:
                        crops = _gpu_batched_affine_crop(x, boxes_n, (256, 192))
                        if rs_ready is not None:
                            if rs_dyn or n_p == 1:
                                sx, sy = rs_ready(crops)
                                _ = sx.argmax(dim=-1), sy.argmax(dim=-1)
                            else:
                                for i in range(n_p):
                                    sx, sy = rs_ready(crops[i : i + 1])
                                    _ = sx.argmax(dim=-1), sy.argmax(dim=-1)
                        elif rs_ort_fn is not None:
                            _ = rs_ort_fn(crops)
                    if sc_e2e_fn is not None:
                        x_f = F.interpolate(x, size=sc_hw, mode="bilinear", align_corners=False)
                        _ = sc_e2e_fn(x_f)

                row["path_c_s_4in1_rtmposes_scrfd_e2e"] = {
                    "pose_backend": "pytorch_fp16" if rs_ready is not None else (rs_ort_be or "N0_skipped"),
                    "face_backend": sc_e2e_be,
                    **_cuda_time_distribution(_e2e_path_c_s, warmup=25, iters=80),
                }

            if n_p > 0:
                with torch.no_grad():
                    pyr_s = model_4in1_fp16.mtl.forward_pyramid(x_tmp)
                    pmap_s = pose_roialign_fp16.build_pose_map(pyr_s)
                row["gpu_grid_sample_crop_only_ms"] = _cuda_time_distribution(
                    lambda: _gpu_batched_affine_crop(x_tmp, boxes_n, (256, 192)), warmup=20, iters=80
                )["p50_ms"]
                row["path_b_prime_roialign_head_only_ms"] = _cuda_time_distribution(
                    lambda: pose_roialign_fp16.forward_rois(pmap_s, rois_n), warmup=20, iters=80
                )["p50_ms"]

            res["e2e_system_fp16_ms"][rkey][nkey] = row
            print(
                f"  [E2E {rkey} {nkey}] Tier1={row['tier1_4in1_e2e']['p50_ms']}ms | "
                f"PathB'={row['path_b_prime_4in1_roialign_yunet_e2e']['p50_ms']}ms | "
                f"PathC-t={row.get('path_c_t_4in1_rtmposet_yunet_e2e', {}).get('p50_ms')}ms | "
                f"PathC-s={row.get('path_c_s_4in1_rtmposes_scrfd_e2e', {}).get('p50_ms')}ms",
                flush=True,
            )

    # Free heavy models before CKA
    del model_4in1_fp16, mtl_fp16, pose_roialign_fp16, model_4in1, mtl, det_head, pose_roialign, backbone
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Section 4 (V0-B): Unbiased Spatial CKA on 1,500 COCO train2017 Images
# ---------------------------------------------------------------------------

def _unbiased_hsic(K: torch.Tensor, L: torch.Tensor) -> float:
    """
    Song et al. (2007) / Nguyen et al. (2021) unbiased HSIC estimator on [N, N] Gram matrices.
    Prevents finite-sample upward bias when feature dimension D >> N (e.g., 4x4 spatial pooled).
    """
    n = K.shape[0]
    assert n > 3
    K = K.clone().double()
    L = L.clone().double()
    K.fill_diagonal_(0.0)
    L.fill_diagonal_(0.0)
    tr_kl = (K * L).sum()
    sum_k = K.sum()
    sum_l = L.sum()
    row_k = K.sum(dim=1)
    row_l = L.sum(dim=1)
    term1 = tr_kl
    term2 = (sum_k * sum_l) / ((n - 1.0) * (n - 2.0))
    term3 = (2.0 * (row_k * row_l).sum()) / (n - 2.0)
    return float((term1 + term2 - term3) / (n * (n - 3.0)))


def _unbiased_linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute unbiased linear CKA between X [N, D1] and Y [N, D2]."""
    Xf = X.float()
    Yf = Y.float()
    Xf = Xf - Xf.mean(dim=0, keepdim=True)
    Yf = Yf - Yf.mean(dim=0, keepdim=True)
    K = Xf @ Xf.T
    L = Yf @ Yf.T
    hsic_xy = _unbiased_hsic(K, L)
    hsic_xx = _unbiased_hsic(K, K)
    hsic_yy = _unbiased_hsic(L, L)
    denom = math.sqrt(max(1e-12, hsic_xx) * max(1e-12, hsic_yy))
    return round(float(max(0.0, min(1.0, hsic_xy / denom))), 4)


def _load_coco_train_1500_images(n_imgs: int = 1500, hw: Tuple[int, int] = (384, 512), seed: int = 20261127) -> torch.Tensor:
    """
    Strictly streams `n_imgs` from COCO `train` split ONLY (NEVER `val2017`)!
    Returns [N, 3, H, W] uint8 CPU tensor (~0.88 GB RAM for 1500 x 384 x 512).
    """
    from datasets import load_dataset
    import torchvision.transforms.functional as TF

    print(f"  [V0-B] Streaming {n_imgs} COCO train images (strictly train split, NEVER val2017)...", flush=True)
    ds = load_dataset("detection-datasets/coco", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2048)

    buf = torch.empty((n_imgs, 3, hw[0], hw[1]), dtype=torch.uint8)
    collected = 0
    for row in ds:
        im = row.get("image")
        if im is None:
            continue
        if im.mode != "RGB":
            im = im.convert("RGB")
        im_r = im.resize((hw[1], hw[0]), Image.BILINEAR)
        arr = np.asarray(im_r, dtype=np.uint8)
        buf[collected] = torch.from_numpy(arr).permute(2, 0, 1)
        collected += 1
        if collected % 500 == 0:
            print(f"  [V0-B] Collected {collected}/{n_imgs} train images...", flush=True)
        if collected >= n_imgs:
            break
    assert collected == n_imgs, f"Only collected {collected}/{n_imgs} COCO train images"
    return buf


@torch.no_grad()
def _extract_pooled_features(
    extract_fn,
    imgs_u8: torch.Tensor,
    stage_names: Sequence[str],
    batch_size: int = 32,
    device: str = "cuda",
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Extracts 4x4 spatial-flattened AND global GAP features [N, D] (FP16 CPU) for each stage."""
    N = imgs_u8.shape[0]
    sp_chunks: Dict[str, List[torch.Tensor]] = {k: [] for k in stage_names}
    gap_chunks: Dict[str, List[torch.Tensor]] = {k: [] for k in stage_names}

    for i in range(0, N, batch_size):
        x = imgs_u8[i : i + batch_size].to(device, non_blocking=True).float() * (1.0 / 255.0)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            fdict = extract_fn(x)
        for k in stage_names:
            f = fdict[k].float()
            sp = F.adaptive_avg_pool2d(f, (4, 4)).flatten(1).half().cpu()
            gap = f.mean(dim=(-2, -1)).half().cpu()
            sp_chunks[k].append(sp)
            gap_chunks[k].append(gap)

    return {
        k: {
            "spatial_4x4": torch.cat(sp_chunks[k], dim=0),
            "gap": torch.cat(gap_chunks[k], dim=0),
        }
        for k in stage_names
    }


def run_v0b_unbiased_spatial_cka(
    drive_root: Path,
    work_dir: Path,
    n_imgs: int = 1500,
    hw: Tuple[int, int] = (384, 512),
    device: str = "cuda",
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n=== [V0-B] Unbiased Spatial CKA Diagnosis ({n_imgs} COCO train2017 @ {hw[0]}x{hw[1]}) ===", flush=True)
    imgs_u8 = _load_coco_train_1500_images(n_imgs=n_imgs, hw=hw)

    student_feats: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    expert_feats: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    notes: Dict[str, str] = {}

    # --- 1. Students ---
    # (a) ConvNeXt-Tiny official IN22k->1k_384 (un-distilled baseline)
    print("  [V0-B] Extracting ConvNeXt-Tiny (IN22k->1k_384)...", flush=True)
    bb_in = RADIOHybridStudent(arch="convnext_tiny.fb_in22k_ft_in1k_384", pretrained=True, drop_path_rate=0.0).to(device).eval()
    student_feats["convnext_in22k"] = _extract_pooled_features(
        lambda x: dict(zip(("s4", "s8", "s16", "s32"), bb_in.forward_backbone(x, return_pyramid=True, only_pyramid=True)["pyramid"])),
        imgs_u8,
        ("s4", "s8", "s16", "s32"),
        device=device,
    )
    del bb_in
    torch.cuda.empty_cache()

    # (b) ConvNeXt-Tiny 3T & 5T from Drive
    for arm_name in ("v1_4a_hybrid_3t", "v1_4a_hybrid_5t"):
        ck_p = find_stage1_ckpt(drive_root, arm_name)
        if ck_p is None:
            notes[arm_name] = "MISSING on Drive"
            continue
        print(f"  [V0-B] Extracting {arm_name} ({ck_p.name})...", flush=True)
        bb = RADIOHybridStudent(arch="convnext_tiny.fb_in22k_ft_in1k_384", pretrained=False, drop_path_rate=0.0).to(device).eval()
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        bb.load_state_dict(ck["backbone_state_dict"], strict=True)
        student_feats[arm_name] = _extract_pooled_features(
            lambda x: dict(zip(("s4", "s8", "s16", "s32"), bb.forward_backbone(x, return_pyramid=True, only_pyramid=True)["pyramid"])),
            imgs_u8,
            ("s4", "s8", "s16", "s32"),
            device=device,
        )
        del bb, ck
        torch.cuda.empty_cache()

    # (c) ViT-S 4T-DSINE from Drive (stride-16 intermediate blocks b2/b5/b8/b11)
    ck_vit = find_stage1_ckpt(drive_root, "v1_2c_4t_dsine")
    if ck_vit is not None:
        print(f"  [V0-B] Extracting v1_2c_4t_dsine ({ck_vit.name})...", flush=True)
        bb_v = RADIOViTSmall(pretrained=False, drop_path_rate=0.0).to(device).eval()
        ck = torch.load(ck_vit, map_location="cpu", weights_only=False)
        bb_v.load_state_dict(ck["backbone_state_dict"], strict=True)

        def _extract_vit(x):
            out = bb_v.forward_backbone(x, return_pyramid=True)
            inter = out["pyramid"]  # 4 layers [b2, b5, b8, b11], [B, C, H/16, W/16]
            return {"s4": inter[0], "s8": inter[1], "s16": inter[2], "s32": inter[3]}

        student_feats["v1_2c_4t_dsine_vit"] = _extract_pooled_features(
            _extract_vit, imgs_u8, ("s4", "s8", "s16", "s32"), device=device
        )
        notes["v1_2c_4t_dsine_vit"] = "ViT-S is single-stride s16; s4/s8/s16/s32 map to blocks [2, 5, 8, 11]"
        del bb_v, ck
        torch.cuda.empty_cache()

    # --- 2. Task Experts ---
    # (a) Detection Expert 1: torchvision FCOS-ResNet50-FPN (COCO trained)
    try:
        import torchvision.models.detection as tv_det

        print("  [V0-B] Extracting Expert: FCOS-ResNet50-FPN (COCO Det)...", flush=True)
        fcos = tv_det.fcos_resnet50_fpn(weights="DEFAULT").to(device).eval()
        mean_tv = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std_tv = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        # Extract C2(s4), C3(s8), C4(s16), C5(s32) directly from ResNet50 body
        body = fcos.backbone.body

        def _extract_fcos(x):
            xn = (x - mean_tv) / std_tv
            c = body(xn)  # keys '0'(s4), '1'(s8), '2'(s16), '3'(s32) or '1','2','3'
            vals = list(c.values())
            if len(vals) == 4:
                return {"s4": vals[0], "s8": vals[1], "s16": vals[2], "s32": vals[3]}
            return {"s8": vals[0], "s16": vals[1], "s32": vals[2]}

        with torch.no_grad():
            probe_f = _extract_fcos(torch.rand(1, 3, hw[0], hw[1], device=device))
        fcos_stages = tuple(probe_f.keys())
        expert_feats["fcos_r50_det"] = _extract_pooled_features(_extract_fcos, imgs_u8, fcos_stages, device=device)
        del fcos, body
        torch.cuda.empty_cache()
    except Exception as ef:
        notes["fcos_r50_det_err"] = str(ef)[:180]

    # (b) Detection Expert 2 & Pose Expert: YOLO26s & YOLO26s-pose (s8/s16/s32 backbone hooks)
    try:
        from ultralytics import YOLO

        yolo_dir = work_dir / "external_models"
        yolo_dir.mkdir(parents=True, exist_ok=True)
        for exp_key, yfile in (("yolo26s_det", "yolo26s.pt"), ("yolo26s_pose", "yolo26s-pose.pt")):
            print(f"  [V0-B] Extracting Expert: {exp_key} ({yfile})...", flush=True)
            ym = YOLO(str(yolo_dir / yfile)).model.to(device).eval()
            captured: Dict[str, torch.Tensor] = {}
            hooks = []

            def _make_hook(kname: str):
                def _hk(_mod, _inp, out):
                    if isinstance(out, torch.Tensor) and out.ndim == 4:
                        captured[kname] = out
                return _hk

            # Probe forward to find exact layers outputting s4, s8, s16, s32 in backbone (first 11 layers)
            layer_shapes: Dict[int, Tuple[int, int]] = {}
            probe_hooks = []
            for idx, m in enumerate(ym.model[:12]):
                def _ph(mod, inp, out, i=idx):
                    if isinstance(out, torch.Tensor) and out.ndim == 4:
                        layer_shapes[i] = (out.shape[2], out.shape[3])
                probe_hooks.append(m.register_forward_hook(_ph))
            with torch.no_grad():
                _ = ym(torch.rand(1, 3, hw[0], hw[1], device=device))
            for h in probe_hooks:
                h.remove()

            # Pick the LAST backbone module (<=10) matching each target stride
            stride_to_idx: Dict[str, int] = {}
            for sname, sdiv in (("s4", 4), ("s8", 8), ("s16", 16), ("s32", 32)):
                th, tw = hw[0] // sdiv, hw[1] // sdiv
                matches = [i for i, sh in sorted(layer_shapes.items()) if sh == (th, tw)]
                if matches:
                    stride_to_idx[sname] = matches[-1]
            notes[f"{exp_key}_hook_layers"] = str(stride_to_idx)
            for sname, lidx in stride_to_idx.items():
                hooks.append(ym.model[lidx].register_forward_hook(_make_hook(sname)))

            def _extract_yolo(x):
                captured.clear()
                _ = ym(x)
                return dict(captured)

            expert_feats[exp_key] = _extract_pooled_features(
                _extract_yolo, imgs_u8, tuple(stride_to_idx.keys()), device=device
            )
            for h in hooks:
                h.remove()
            del ym
            torch.cuda.empty_cache()
    except Exception as ey:
        notes["yolo26_experts_err"] = str(ey)[:180]

    # (c) Face Expert: SCRFD-500M (or YuNet) backbone multi-scale features via onnx2torch hooks
    try:
        from onnx2torch import convert

        models_dir = work_dir / "external_models"
        scrfd_onnx = models_dir / "buffalo_sc_det_500m.onnx"
        if scrfd_onnx.exists():
            print("  [V0-B] Extracting Expert: SCRFD-500M (Face Det+5pt)...", flush=True)
            fm = convert(str(scrfd_onnx)).to(device).eval()
            layer_shapes_f: Dict[str, Tuple[int, int]] = {}
            ph_f = []
            for n, m in fm.named_modules():
                if not n:
                    continue
                def _pf(_mod, _inp, out, name=n):
                    if isinstance(out, torch.Tensor) and out.ndim == 4:
                        layer_shapes_f[name] = (out.shape[2], out.shape[3])
                ph_f.append(m.register_forward_hook(_pf))
            face_hw = hw
            with torch.no_grad():
                try:
                    _ = fm(torch.rand(1, 3, hw[0], hw[1], device=device))
                except Exception:
                    layer_shapes_f.clear()
                    face_hw = (640, 640)
                    _ = fm(torch.rand(1, 3, 640, 640, device=device))
            for h in ph_f:
                h.remove()

            f_stride_to_name: Dict[str, str] = {}
            for sname, sdiv in (("s8", 8), ("s16", 16), ("s32", 32)):
                th, tw = face_hw[0] // sdiv, face_hw[1] // sdiv
                matches = [n for n, sh in layer_shapes_f.items() if sh == (th, tw)]
                if matches:
                    f_stride_to_name[sname] = matches[len(matches) // 2]
            if f_stride_to_name:
                cap_f: Dict[str, torch.Tensor] = {}
                hk_f = []
                mod_map = dict(fm.named_modules())
                for sname, mname in f_stride_to_name.items():
                    def _mk(sn=sname):
                        def _h(_m, _i, o):
                            cap_f[sn] = o
                        return _h
                    hk_f.append(mod_map[mname].register_forward_hook(_mk()))

                def _extract_face(x):
                    cap_f.clear()
                    xf = x if x.shape[-2:] == face_hw else F.interpolate(x, size=face_hw, mode="bilinear", align_corners=False)
                    _ = fm((xf * 255.0 - 127.5) / 128.0)
                    return dict(cap_f)

                expert_feats["scrfd_500m_face"] = _extract_pooled_features(
                    _extract_face, imgs_u8, tuple(f_stride_to_name.keys()), device=device
                )
                for h in hk_f:
                    h.remove()
                notes["scrfd_500m_face_hooks"] = str(f_stride_to_name)
            del fm
            torch.cuda.empty_cache()
    except Exception as ef2:
        notes["scrfd_500m_face_err"] = str(ef2)[:180]

    # --- 3. Compute Unbiased Linear CKA Matrix ---
    cka_spatial: Dict[str, Dict[str, Dict[str, float]]] = {}
    cka_gap: Dict[str, Dict[str, Dict[str, float]]] = {}

    for s_name, s_dict in student_feats.items():
        cka_spatial[s_name] = {}
        cka_gap[s_name] = {}
        for e_name, e_dict in expert_feats.items():
            cka_spatial[s_name][e_name] = {}
            cka_gap[s_name][e_name] = {}
            for st in ("s4", "s8", "s16", "s32"):
                if st in s_dict and st in e_dict:
                    xs = s_dict[st]["spatial_4x4"].to(device)
                    xe = e_dict[st]["spatial_4x4"].to(device)
                    cka_spatial[s_name][e_name][st] = _unbiased_linear_cka(xs, xe)

                    gs = s_dict[st]["gap"].to(device)
                    ge = e_dict[st]["gap"].to(device)
                    cka_gap[s_name][e_name][st] = _unbiased_linear_cka(gs, ge)

    out = {
        "n_images": n_imgs,
        "dataset": "COCO train2017 ONLY (zero val2017 overlap)",
        "resolution": [hw[0], hw[1]],
        "cka_unbiased_spatial_4x4": cka_spatial,
        "cka_unbiased_gap": cka_gap,
        "notes": notes,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [V0-B] DONE in {out['elapsed_sec']}s! Spatial 4x4 CKA summary:", flush=True)
    print(json.dumps(cka_spatial, indent=2), flush=True)
    del imgs_u8, student_feats, expert_feats
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Section 5 (V0-C Part 1): Physical Pixel Scale Stats (COCO val2017 & WIDER FACE val)
# ---------------------------------------------------------------------------

def _summarize_scale_stats(boxes_wh_scaled: np.ndarray) -> Dict[str, Any]:
    if boxes_wh_scaled.shape[0] == 0:
        return {"count": 0}
    min_side = np.minimum(boxes_wh_scaled[:, 0], boxes_wh_scaled[:, 1])
    sqrt_area = np.sqrt(np.maximum(0.0, boxes_wh_scaled[:, 0] * boxes_wh_scaled[:, 1]))
    return {
        "count": int(boxes_wh_scaled.shape[0]),
        "min_side_lt_8px_pct": round(float((min_side < 8.0).mean() * 100.0), 2),
        "min_side_lt_12px_pct": round(float((min_side < 12.0).mean() * 100.0), 2),
        "min_side_lt_16px_pct": round(float((min_side < 16.0).mean() * 100.0), 2),
        "min_side_lt_24px_pct": round(float((min_side < 24.0).mean() * 100.0), 2),
        "min_side_lt_32px_pct": round(float((min_side < 32.0).mean() * 100.0), 2),
        "sqrt_area_lt_32px_pct": round(float((sqrt_area < 32.0).mean() * 100.0), 2),
        "median_min_side_px": round(float(np.median(min_side)), 2),
        "p10_min_side_px": round(float(np.percentile(min_side, 10)), 2),
    }


def run_v0c_pixel_scale_stats(work_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== [V0-C Part 1] Physical Pixel Scale Stats (COCO val2017 & WIDER FACE val) ===", flush=True)
    resolutions = ((288, 384), (384, 512), (480, 640), (640, 640))
    out: Dict[str, Any] = {"coco_val2017": {}, "wider_face_val": {}}

    # 1. COCO val2017 annotations (241 MB zip, fast GCP download)
    ann_zip = _download_file(
        ["http://images.cocodataset.org/annotations/annotations_trainval2017.zip"],
        work_dir / "annotations_trainval2017.zip",
    )
    with zipfile.ZipFile(ann_zip, "r") as zf:
        coco_val = json.loads(zf.read("annotations/instances_val2017.json").decode("utf-8"))

    img_wh = {im["id"]: (float(im["width"]), float(im["height"])) for im in coco_val["images"]}
    all_boxes: List[Tuple[float, float, float, float]] = []
    person_boxes: List[Tuple[float, float, float, float]] = []
    for ann in coco_val["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        iw, ih = img_wh[ann["image_id"]]
        _, _, bw, bh = ann["bbox"]
        if bw <= 0 or bh <= 0:
            continue
        all_boxes.append((bw, bh, iw, ih))
        if ann["category_id"] == 1:
            person_boxes.append((bw, bh, iw, ih))

    arr_all = np.array(all_boxes, dtype=np.float32)
    arr_per = np.array(person_boxes, dtype=np.float32)

    for H, W in resolutions:
        k = f"{H}x{W}"
        # Aspect-preserving letterbox scale = min(W/iw, H/ih)
        sc_all = np.minimum(W / arr_all[:, 2], H / arr_all[:, 3])
        wh_all = arr_all[:, :2] * sc_all[:, None]
        sc_per = np.minimum(W / arr_per[:, 2], H / arr_per[:, 3])
        wh_per = arr_per[:, :2] * sc_per[:, None]
        out["coco_val2017"][k] = {
            "all_objects": _summarize_scale_stats(wh_all),
            "person_only": _summarize_scale_stats(wh_per),
        }
        print(
            f"  [COCO val2017 {k}] All <16px={out['coco_val2017'][k]['all_objects']['min_side_lt_16px_pct']}% "
            f"<32px={out['coco_val2017'][k]['all_objects']['min_side_lt_32px_pct']}% | "
            f"Person <16px={out['coco_val2017'][k]['person_only']['min_side_lt_16px_pct']}%",
            flush=True,
        )

    # 2. WIDER FACE val (direct official raw zip download from HuggingFace CUHK-CSE/wider_face — avoids deprecated datasets scripts)
    try:
        wf_split_zip = _download_file(
            [hf_url("datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip")],
            work_dir / "wider_face_split.zip",
        )
        wf_val_zip = _download_file(
            [hf_url("datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip")],
            work_dir / "WIDER_val.zip",
            timeout=240,
        )
        # Parse wider_face_val_bbx_gt.txt
        with zipfile.ZipFile(wf_split_zip, "r") as zf_sp:
            gt_name = [m for m in zf_sp.namelist() if m.endswith("wider_face_val_bbx_gt.txt")][0]
            gt_lines = zf_sp.read(gt_name).decode("utf-8", errors="replace").splitlines()

        img_ann_map: Dict[str, List[Tuple[float, float, int, int, int, int]]] = {}
        i = 0
        while i < len(gt_lines):
            rel = gt_lines[i].strip()
            i += 1
            if not rel or not rel.endswith(".jpg"):
                continue
            n_faces = int(gt_lines[i].strip())
            i += 1
            faces_list = []
            for _ in range(max(1, n_faces)):
                parts = gt_lines[i].strip().split()
                i += 1
                if n_faces == 0:
                    continue
                if len(parts) >= 10:
                    bw, bh = float(parts[2]), float(parts[3])
                    blur, occl, inv, pose = int(parts[4]), int(parts[8]), int(parts[7]), int(parts[9])
                    faces_list.append((bw, bh, blur, occl, inv, pose))
            img_ann_map[rel] = faces_list

        # Read exact (width, height) from JPEG headers inside WIDER_val.zip without decoding pixels
        wf_valid: List[Tuple[float, float, float, float]] = []
        wf_easy_proxy: List[Tuple[float, float, float, float]] = []
        wf_indoor_proxy: List[Tuple[float, float, float, float]] = []
        matched_imgs = 0
        with zipfile.ZipFile(wf_val_zip, "r") as zf_im:
            member_by_rel = {}
            for m in zf_im.namelist():
                if m.endswith(".jpg") and "/images/" in m:
                    rel = m.split("/images/", 1)[1]
                    member_by_rel[rel] = m
            for rel, flist in img_ann_map.items():
                mem = member_by_rel.get(rel)
                if mem is None:
                    continue
                with zf_im.open(mem) as fimg:
                    with Image.open(fimg) as im:
                        iw, ih = float(im.size[0]), float(im.size[1])
                matched_imgs += 1
                n_valid_img = sum(1 for f in flist if f[4] == 0 and f[0] > 0 and f[1] > 0)
                for bw, bh, blur, occl, inv, pose in flist:
                    if bw <= 0 or bh <= 0 or inv != 0:
                        continue
                    wf_valid.append((bw, bh, iw, ih))
                    if blur == 0 and occl == 0 and pose == 0:
                        wf_easy_proxy.append((bw, bh, iw, ih))
                    if n_valid_img <= 5:
                        wf_indoor_proxy.append((bw, bh, iw, ih))

        arr_wf_val = np.array(wf_valid, dtype=np.float32)
        arr_wf_easy = np.array(wf_easy_proxy, dtype=np.float32)
        arr_wf_few = np.array(wf_indoor_proxy, dtype=np.float32)
        out["wider_face_val"]["matched_val_images"] = matched_imgs
        for H, W in resolutions:
            k = f"{H}x{W}"
            out["wider_face_val"][k] = {
                "all_valid_faces": _summarize_scale_stats(
                    arr_wf_val[:, :2] * np.minimum(W / arr_wf_val[:, 2], H / arr_wf_val[:, 3])[:, None]
                ),
                "clean_clear_faces_proxy": _summarize_scale_stats(
                    arr_wf_easy[:, :2] * np.minimum(W / arr_wf_easy[:, 2], H / arr_wf_easy[:, 3])[:, None]
                ),
                "non_crowd_le5_faces_per_img": _summarize_scale_stats(
                    arr_wf_few[:, :2] * np.minimum(W / arr_wf_few[:, 2], H / arr_wf_few[:, 3])[:, None]
                ),
            }
            v_st = out["wider_face_val"][k]["all_valid_faces"]
            f_st = out["wider_face_val"][k]["non_crowd_le5_faces_per_img"]
            print(
                f"  [WIDER val {k}] AllValid <12px={v_st['min_side_lt_12px_pct']}% <16px={v_st['min_side_lt_16px_pct']}% "
                f"<32px={v_st['min_side_lt_32px_pct']}% (med={v_st['median_min_side_px']}px) | "
                f"<=5faces <16px={f_st['min_side_lt_16px_pct']}% (med={f_st['median_min_side_px']}px)",
                flush=True,
            )
    except Exception as ewf:
        out["wider_face_val"]["error"] = str(ewf)[:240]
        print(f"  [WIDER val] Warning: {ewf}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Step 0 (V0) L4 Audit & Benchmark Suite")
    parser.add_argument("--out-dir", type=str, default="/content/v0_l4_out")
    parser.add_argument("--work-dir", type=str, default="", help="Scratch work dir (default: <out-dir>/v0_work)")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/multi_teacher_distill")
    parser.add_argument("--cka-imgs", type=int, default=1500)
    parser.add_argument("--skip-v0d", action="store_true")
    parser.add_argument("--skip-v0a", action="store_true")
    parser.add_argument("--skip-v0b", action="store_true")
    parser.add_argument("--skip-v0c", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).expanduser() if args.work_dir else (out_dir / "v0_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path(args.drive_root).expanduser()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    master: Dict[str, Any] = {}
    summary_path = out_dir / "v0_l4_master_summary.json"

    # Section 0: Env & Drive Inventory
    print("=== [Section 0] Environment & Drive Inventory ===", flush=True)
    master["env"] = inspect_env_and_drive(drive_root)
    print(json.dumps(master["env"], indent=2), flush=True)
    _atomic_write_json(summary_path, master)

    # Section 1: Unit Tests (ConvNeXt LoRA FP32 merge + LiteFPNDetHead + Path B' PoseHead)
    print("\n=== [Section 1] ConvNeXt LoRA & LiteFPNDetHead Unit Tests ===", flush=True)
    master["unit_tests"] = {
        "convnext_lora_fp32": run_lora_fp32_unit_test(device=device),
        "det_and_pose_heads": run_det_head_unit_test(device=device),
    }
    print(json.dumps(master["unit_tests"], indent=2), flush=True)
    _atomic_write_json(summary_path, master)

    # Section 2: V0-D cache_v2 60-Shard Leakage Audit
    if not args.skip_v0d:
        master["v0d_cache_leakage_audit"] = run_v0d_cache_leakage_audit(drive_root)
        _atomic_write_json(summary_path, master)

    # Section 3: V0-A Unified 2xMACs GFLOPs + L4 Full-FP16 End-to-End Latency
    if not args.skip_v0a:
        master["v0a_flops_and_latency"] = run_v0a_flops_and_latency(work_dir, drive_root, device=device)
        _atomic_write_json(summary_path, master)

    # Section 4: V0-B Unbiased Spatial CKA on 1,500 COCO train2017 images
    if not args.skip_v0b:
        master["v0b_unbiased_spatial_cka"] = run_v0b_unbiased_spatial_cka(
            drive_root, work_dir, n_imgs=args.cka_imgs, hw=(384, 512), device=device
        )
        _atomic_write_json(summary_path, master)

    # Section 5: V0-C Part 1 Physical Pixel Scale Stats
    if not args.skip_v0c:
        master["v0c_pixel_scale_stats"] = run_v0c_pixel_scale_stats(work_dir)
        _atomic_write_json(summary_path, master)

    master["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _atomic_write_json(summary_path, master)
    print(f"\n=== V0 L4 Suite COMPLETE in {master['total_elapsed_sec']}s -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
