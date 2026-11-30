"""
Fast parallel COCO 2017 downloader/extractor, deterministic train/held-out split,
standard 1x detection dataset with aspect-preserving multi-scale jitter, and
official pycocotools NMS evaluator for v2 Step 1 & Step 2.

Anti-leakage rules strictly enforced:
  - Deterministic split on `instances_train2017.json` (seed=42):
      115,787 train pool / 2,500 held-out val for training diagnostics.
  - Official `val2017` (5,000 images) is ONLY evaluated ONCE on `last.pt`
    at the end of training — NEVER used for hyperparameter tuning or early stopping.
  - Protocol explicitly tagged as NMS (score_thresh=0.05, nms_iou=0.60, max_dets=100),
    never mixed with YOLO26 e2e (nms=False) numbers.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset


_DEFAULT_HF_ENDPOINT = "https://huggingface.co"
_DEFAULT_GITHUB_RAW = "https://raw.githubusercontent.com"


def hf_endpoint() -> str:
    """Return active HuggingFace endpoint (respects ``HF_ENDPOINT`` env var)."""
    ep = os.environ.get("HF_ENDPOINT", _DEFAULT_HF_ENDPOINT).strip().rstrip("/")
    return ep or _DEFAULT_HF_ENDPOINT


def hf_url(path: str) -> str:
    """Build a HuggingFace URL relative to the active ``HF_ENDPOINT``."""
    return f"{hf_endpoint()}/{path.lstrip('/')}"


def resolve_hf_url(url: str) -> str:
    """Dynamically rewrite a default HuggingFace URL to the active ``HF_ENDPOINT``."""
    if url.startswith(_DEFAULT_HF_ENDPOINT + "/") or url == _DEFAULT_HF_ENDPOINT:
        return hf_endpoint() + url[len(_DEFAULT_HF_ENDPOINT):]
    return url


def resolve_github_raw_urls(url: str) -> List[str]:
    """Return mirror-first URL candidates for ``raw.githubusercontent.com`` when ``GITHUB_RAW_MIRROR`` is set."""
    mirror = os.environ.get("GITHUB_RAW_MIRROR", "").strip().rstrip("/")
    if mirror and url.startswith(_DEFAULT_GITHUB_RAW + "/"):
        return [mirror + url[len(_DEFAULT_GITHUB_RAW):], url]
    return [url]


def _probe_http_range(url: str, timeout: int = 20) -> Tuple[Optional[int], bool, str]:
    """Return (content_length, supports_range, final_url) using requests or urllib."""
    try:
        import requests

        r = requests.head(url, allow_redirects=True, timeout=timeout)
        final_url = r.url
        cl = r.headers.get("Content-Length")
        ar = r.headers.get("Accept-Ranges", "").lower()
        size = int(cl) if cl is not None and cl.isdigit() else None
        supports = "bytes" in ar
        if size is not None and not supports:
            r2 = requests.get(final_url, headers={"Range": "bytes=0-0"}, stream=True, timeout=timeout)
            supports = r2.status_code == 206
            r2.close()
        return size, supports, final_url
    except Exception:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            ar = (resp.headers.get("Accept-Ranges") or "").lower()
            size = int(cl) if cl is not None and cl.isdigit() else None
            return size, ("bytes" in ar), resp.geturl()


def fast_download_file(
    url: str,
    dst: Path,
    num_workers: int = 16,
    chunk_mb: int = 32,
    drive_cache_dir: Optional[Path] = None,
    min_expected_bytes: int = 1_000_000,
) -> float:
    """
    Download a large file rapidly via 16-connection HTTP Range requests (with
    read-only Drive cache reuse and curl fallback). Returns elapsed seconds.
    """
    url = resolve_hf_url(url)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size >= min_expected_bytes:
        print(f"  [FastDL] Reusing local {dst.name} ({dst.stat().st_size/1e9:.2f} GB)", flush=True)
        return 0.0

    # 1. Optional read-only Drive zip cache reuse (sequential linear copy -> fast on DriveFS)
    if drive_cache_dir is not None:
        cached = drive_cache_dir / dst.name
        if cached.exists() and cached.stat().st_size >= min_expected_bytes:
            t0 = time.time()
            print(f"  [FastDL] Copying cached {cached} -> {dst}...", flush=True)
            part = dst.with_suffix(dst.suffix + ".part")
            shutil.copyfile(cached, part)
            os.replace(part, dst)
            dt = time.time() - t0
            gb = dst.stat().st_size / 1e9
            print(f"  [FastDL] Copied {dst.name}: {gb:.2f} GB in {dt:.1f}s ({gb*1000/max(0.1, dt):.1f} MB/s)", flush=True)
            return round(dt, 1)

    t0 = time.time()
    total_size, supports_range, final_url = None, False, url
    try:
        total_size, supports_range, final_url = _probe_http_range(url)
    except Exception as exc:
        print(f"  [FastDL] HEAD probe failed ({exc}); falling back to curl", flush=True)

    # 2. Parallel 16-connection HTTP Range downloader (32 MB chunks + os.pwrite)
    if supports_range and total_size is not None and total_size > chunk_mb * 1024 * 1024:
        try:
            import requests
            from requests.adapters import HTTPAdapter

            chunk_bytes = chunk_mb * 1024 * 1024
            ranges: List[Tuple[int, int]] = []
            for start in range(0, total_size, chunk_bytes):
                end = min(total_size - 1, start + chunk_bytes - 1)
                ranges.append((start, end))

            print(
                f"  [FastDL] Parallel {num_workers}x Range download {dst.name}: "
                f"{total_size/1e9:.2f} GB ({len(ranges)} chunks)...",
                flush=True,
            )
            part = dst.with_suffix(dst.suffix + ".part")
            fd = os.open(str(part), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            os.ftruncate(fd, total_size)

            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=num_workers * 2, pool_maxsize=num_workers * 2)
            session.mount("http://", adapter)
            session.mount("https://", adapter)

            def _fetch_chunk(bounds: Tuple[int, int]) -> int:
                s_b, e_b = bounds
                expected = e_b - s_b + 1
                last_err: Optional[Exception] = None
                for attempt in range(5):
                    try:
                        resp = session.get(
                            final_url,
                            headers={"Range": f"bytes={s_b}-{e_b}"},
                            stream=True,
                            timeout=(15, 90),
                        )
                        if resp.status_code not in (200, 206):
                            raise RuntimeError(f"HTTP {resp.status_code}")
                        pos = s_b
                        written = 0
                        for blk in resp.iter_content(chunk_size=1024 * 1024):
                            if blk:
                                os.pwrite(fd, blk, pos)
                                pos += len(blk)
                                written += len(blk)
                        resp.close()
                        if written != expected:
                            raise RuntimeError(f"Short chunk: got {written}, expected {expected}")
                        return written
                    except Exception as exc:
                        last_err = exc
                        time.sleep(min(10.0, 1.5 * (attempt + 1)))
                raise RuntimeError(f"Chunk {s_b}-{e_b} failed after 5 retries: {last_err}")

            bytes_done = 0
            last_log = t0
            try:
                with ThreadPoolExecutor(max_workers=num_workers) as ex:
                    futs = [ex.submit(_fetch_chunk, r) for r in ranges]
                    for fut in as_completed(futs):
                        bytes_done += fut.result()
                        now = time.time()
                        if now - last_log >= 20.0:
                            pct = 100.0 * bytes_done / total_size
                            mbps = (bytes_done / 1e6) / max(0.1, now - t0)
                            print(f"    [FastDL] {dst.name}: {pct:5.1f}% ({mbps:.1f} MB/s)", flush=True)
                            last_log = now
            finally:
                os.close(fd)
                session.close()

            if part.stat().st_size != total_size:
                raise RuntimeError(f"Size mismatch: {part.stat().st_size} != {total_size}")
            os.replace(part, dst)
            dt = time.time() - t0
            gb = total_size / 1e9
            print(
                f"  [FastDL] Done {dst.name}: {gb:.2f} GB in {dt:.1f}s ({gb*1000/max(0.1, dt):.1f} MB/s)",
                flush=True,
            )
            return round(dt, 1)
        except Exception as exc:
            print(f"  [FastDL] Parallel range failed ({exc}); falling back to curl...", flush=True)

    # 3. Single-stream curl / urllib fallback
    part = dst.with_suffix(dst.suffix + ".part")
    print(f"  [FastDL] Downloading {dst.name} via curl...", flush=True)
    rc = os.system(f"curl -fL --retry 3 -sS -o '{part}' '{url}'")
    if rc != 0:
        urllib.request.urlretrieve(url, str(part))
    os.replace(part, dst)
    dt = time.time() - t0
    gb = dst.stat().st_size / 1e9
    print(f"  [FastDL] Done {dst.name}: {gb:.2f} GB in {dt:.1f}s ({gb*1000/max(0.1, dt):.1f} MB/s)", flush=True)
    return round(dt, 1)


def _fast_unzip(zip_path: Path, dst_dir: Path) -> float:
    t0 = time.time()
    rc = os.system(f"unzip -q -o '{zip_path}' -d '{dst_dir}'")
    if rc != 0:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dst_dir)
    return round(time.time() - t0, 1)


def prepare_coco2017(
    coco_root: Path,
    include_val: bool = True,
    drive_cache_dir: Optional[Path] = None,
    num_workers: int = 16,
    include_train: bool = True,
) -> Dict[str, float]:
    """Download & extract official COCO 2017 (annotations + optional train2017/val2017) to local disk."""
    coco_root.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, float] = {}

    ann_dir = coco_root / "annotations"
    if (include_train and not (ann_dir / "instances_train2017.json").exists()) or (
        include_val and not (ann_dir / "instances_val2017.json").exists()
    ):
        z_ann = coco_root / "annotations_trainval2017.zip"
        timings["dl_ann_sec"] = fast_download_file(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            z_ann,
            num_workers=num_workers,
            drive_cache_dir=drive_cache_dir,
            min_expected_bytes=200_000_000,
        )
        timings["unzip_ann_sec"] = _fast_unzip(z_ann, coco_root)
        z_ann.unlink(missing_ok=True)

    train_dir = coco_root / "train2017"
    if include_train and (not train_dir.exists() or len(list(train_dir.glob("*.jpg"))) < 118000):
        z_tr = coco_root / "train2017.zip"
        timings["dl_train_sec"] = fast_download_file(
            "http://images.cocodataset.org/zips/train2017.zip",
            z_tr,
            num_workers=num_workers,
            drive_cache_dir=drive_cache_dir,
            min_expected_bytes=18_000_000_000,
        )
        timings["unzip_train_sec"] = _fast_unzip(z_tr, coco_root)
        z_tr.unlink(missing_ok=True)

    if include_val:
        val_dir = coco_root / "val2017"
        if not val_dir.exists() or len(list(val_dir.glob("*.jpg"))) < 4990:
            z_val = coco_root / "val2017.zip"
            timings["dl_val_sec"] = fast_download_file(
                "http://images.cocodataset.org/zips/val2017.zip",
                z_val,
                num_workers=num_workers,
                drive_cache_dir=drive_cache_dir,
                min_expected_bytes=750_000_000,
            )
            timings["unzip_val_sec"] = _fast_unzip(z_val, coco_root)
            z_val.unlink(missing_ok=True)

    return timings


def get_coco_train_heldout_split(
    coco_train_json: Dict[str, Any],
    n_heldout: int = 2500,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Deterministic 115,787 train / 2,500 held-out split matching V0-C2 (never touches val2017)."""
    all_img_ids = sorted(im["id"] for im in coco_train_json["images"])
    rng = random.Random(seed)
    shuffled = list(all_img_ids)
    rng.shuffle(shuffled)
    heldout_ids = sorted(shuffled[:n_heldout])
    train_ids = sorted(shuffled[n_heldout:])
    return train_ids, heldout_ids


class COCODetDataset(Dataset):
    """
    Aspect-preserving letterbox COCO detection dataset returning [3, H, W] float32 in [0, 1]
    and xyxy boxes in resized pixel coordinates.
    - Train: multi-scale random resize-crop/pad (0.8..1.2x), horizontal flip (p=0.5),
             mild photometric brightness/contrast jitter (p=0.5).
    - Eval : deterministic top-left letterbox (exact `scale` for lossless projection back
             to original COCO image coordinates).
    """

    def __init__(
        self,
        img_dir: Path,
        coco_json: Dict[str, Any],
        image_ids: Optional[List[int]] = None,
        out_hw: Tuple[int, int] = (384, 512),
        is_train: bool = True,
        scale_jitter: Tuple[float, float] = (0.80, 1.20),
    ):
        self.img_dir = Path(img_dir)
        self.out_hw = (int(out_hw[0]), int(out_hw[1]))
        self.is_train = bool(is_train)
        self.scale_jitter = scale_jitter

        cat_ids = sorted(c["id"] for c in coco_json["categories"])
        self.cat_id_to_contig = {cid: i for i, cid in enumerate(cat_ids)}
        self.contig_to_cat_id = {i: cid for i, cid in enumerate(cat_ids)}

        img_map = {im["id"]: im for im in coco_json["images"]}
        if image_ids is None:
            image_ids = sorted(img_map.keys())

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
                "id": int(iid),
                "file_name": im_info["file_name"],
                "width": float(im_info["width"]),
                "height": float(im_info["height"]),
                "anns": anns,
            })

    def __len__(self) -> int:
        return len(self.records)

    def _build_letterbox(
        self, im: Image.Image, anns: List[Dict], H: int, W: int, s_jit: float = 1.0, random_pos: bool = False
    ) -> Tuple[np.ndarray, List[List[float]], List[int], float]:
        iw, ih = im.size
        base_scale = min(W / float(iw), H / float(ih))
        eff_scale = base_scale * s_jit
        nw = max(1, int(round(iw * eff_scale)))
        nh = max(1, int(round(ih * eff_scale)))
        im_r = im.resize((nw, nh), Image.BILINEAR)
        arr_r = np.asarray(im_r, dtype=np.uint8)

        arr = np.full((H, W, 3), 114, dtype=np.uint8)
        if random_pos:
            if nw <= W:
                ox = random.randint(0, W - nw)
                src_x1, dst_x1, copy_w = 0, ox, nw
            else:
                cx = random.randint(0, nw - W)
                ox = -cx
                src_x1, dst_x1, copy_w = cx, 0, W

            if nh <= H:
                oy = random.randint(0, H - nh)
                src_y1, dst_y1, copy_h = 0, oy, nh
            else:
                cy = random.randint(0, nh - H)
                oy = -cy
                src_y1, dst_y1, copy_h = cy, 0, H
            arr[dst_y1 : dst_y1 + copy_h, dst_x1 : dst_x1 + copy_w] = arr_r[
                src_y1 : src_y1 + copy_h, src_x1 : src_x1 + copy_w
            ]
        else:
            ox, oy = 0, 0
            copy_h, copy_w = min(H, nh), min(W, nw)
            arr[:copy_h, :copy_w] = arr_r[:copy_h, :copy_w]

        boxes: List[List[float]] = []
        labels: List[int] = []
        for ann in anns:
            x, y, bw, bh = ann["bbox"]
            orig_x1 = x * eff_scale + ox
            orig_y1 = y * eff_scale + oy
            orig_x2 = (x + bw) * eff_scale + ox
            orig_y2 = (y + bh) * eff_scale + oy
            orig_area = max(1e-6, (orig_x2 - orig_x1) * (orig_y2 - orig_y1))

            x1 = max(0.0, min(float(W), orig_x1))
            y1 = max(0.0, min(float(H), orig_y1))
            x2 = max(0.0, min(float(W), orig_x2))
            y2 = max(0.0, min(float(H), orig_y2))
            cw, ch = x2 - x1, y2 - y1
            if cw > 1.5 and ch > 1.5 and ((cw * ch) / orig_area >= 0.25 or not random_pos):
                boxes.append([x1, y1, x2, y2])
                labels.append(self.cat_id_to_contig[ann["category_id"]])

        return arr, boxes, labels, float(eff_scale)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        rec = self.records[idx]
        H, W = self.out_hw
        with Image.open(self.img_dir / rec["file_name"]) as im:
            im = im.convert("RGB")
            if self.is_train and random.random() < 0.5:
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.88, 1.12))
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.88, 1.12))

            if self.is_train and random.random() < 0.6:
                s_jit = random.uniform(self.scale_jitter[0], self.scale_jitter[1])
                arr, boxes, labels, scale = self._build_letterbox(
                    im, rec["anns"], H, W, s_jit=s_jit, random_pos=True
                )
                if not boxes:
                    arr, boxes, labels, scale = self._build_letterbox(
                        im, rec["anns"], H, W, s_jit=1.0, random_pos=False
                    )
            else:
                arr, boxes, labels, scale = self._build_letterbox(
                    im, rec["anns"], H, W, s_jit=1.0, random_pos=False
                )

        if self.is_train and random.random() < 0.5:
            arr = arr[:, ::-1].copy()
            for b in boxes:
                ox1, ox2 = b[0], b[2]
                b[0] = float(W) - ox2
                b[2] = float(W) - ox1

        img_t = torch.from_numpy(arr).permute(2, 0, 1).float().mul_(1.0 / 255.0)
        target = {
            "image_id": rec["id"],
            "scale": float(scale),
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long),
        }
        return img_t, target


def collate_det(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


@torch.no_grad()
def evaluate_coco_split(
    model: torch.nn.Module,
    loader: DataLoader,
    coco_gt,
    eval_img_ids: List[int],
    contig_to_cat_id: Dict[int, int],
    hw: Tuple[int, int],
    device: str = "cuda",
    score_thresh: float = 0.05,
    nms_iou_thresh: float = 0.60,
    max_dets: int = 100,
) -> Dict[str, Any]:
    """
    Evaluate a LiteFCOSDetector or Shared4In1Model on a COCO split using pycocotools.
    Protocol: NMS (score_thresh=0.05, nms_iou=0.60, max_dets=100).
    """
    from pycocotools.cocoeval import COCOeval

    model.eval()
    det_head = model.det_head  # type: ignore[attr-defined]
    is_shared_4in1 = hasattr(model, "mtl")
    results_json: List[Dict[str, Any]] = []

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
            for b, s, l in zip(bxs, scs, lbs):
                results_json.append({
                    "image_id": iid,
                    "category_id": int(contig_to_cat_id[int(l)]),
                    "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                    "score": float(s),
                })

    if not results_json:
        return {
            "AP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "AP_S": 0.0,
            "AP_M": 0.0,
            "AP_L": 0.0,
            "person_AP": 0.0,
            "person_AP50": 0.0,
            "person_AP75": 0.0,
            "num_dets": 0,
            "eval_sec": round(time.time() - t0, 1),
            "protocol": f"NMS (score_thresh={score_thresh}, nms_iou={nms_iou_thresh}, max_dets={max_dets})",
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(results_json)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = eval_img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        s = ev.stats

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
        "person_AP75": round(float(sp[2] * 100.0), 2),
        "num_dets": len(results_json),
        "eval_sec": round(time.time() - t0, 1),
        "protocol": f"NMS (score_thresh={score_thresh}, nms_iou={nms_iou_thresh}, max_dets={max_dets})",
    }
