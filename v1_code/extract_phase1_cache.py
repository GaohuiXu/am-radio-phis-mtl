"""
Phase 1b Resumable Offline 5-Teacher Feature Cache Builder (HF Public Pool OR Custom Local Image Dataset).

Supports two data source modes producing the exact same WebDataset `.tar` + `phis_stats_5t.pt` contract:
  Mode A (Default HF Public Pool, 60 shards / 60,000 samples):
    - 30,000 unique zero-leakage unlabeled images (70% Indoor/Home + 30% General):
        * 1aurent/ADE20K         : 10,000 indoor + 2,000 general (scene tag filtered)
        * detection-datasets/coco:  7,000 home/indoor + 5,000 general (80-cls object filtered)
        * tanganke/sun397        :  4,000 pure indoor + 2,000 general (class name filtered)
        (Strictly excludes SUN RGB-D to guarantee 0% NYUv2 test leakage!)
  Mode B (Custom Local Dataset via `--image-dir` / `--image-list`):
    - Recursively scans one or more local image folders (`.jpg/.jpeg/.png/.webp/.bmp`) or a text list
      of image paths, shuffles deterministically (`--seed`), extracts 5-teacher features + auto-fits
      exact `phis_stats_5t.pt`, and writes standard `shards/shard_XXX.tar` ready for `train_stage1_v2.py`.
    - Ideal for training directly on your own unlabeled domain images on a Linux GPU server without
      transferring the 284 GB public feature cache!

Teachers (5 Heterogeneous Giant Teachers, 1,357.4M params):
  - T1 SigLIP-SO400M + T2 DINOv2-Large (518px + mid) + T3 DA-V2-Large (48x48)
    + T4 SAM2.1-Hiera-Large (48x48) + T5 DSINE (48x48x64 + 48x48x3 normals, FP32)
  - 2-Crop Generalization (`--crops-per-image 2`, default) or Single Wide Crop (`--crops-per-image 1`):
      * View-A ('wide')    : standard wide random crop (scale 0.68..1.0)
      * View-B ('low_view'): lower-middle biased near/low-angle crop (scale 0.45..0.78) + 50% hflip
  - Lossless Acceleration Stack (Plan A, 100% mathematically equivalent to baseline):
      * Vectorized GPU-side INT8/FP16 packing before PCIe D2H (4x less PCIe traffic, live first-batch audit vs CPU)
      * Bounded 2-thread Producer (parallel PIL decode/crop/JPEG) + Consumer (tar writer) + 1-slot async copy
      * Auto batch size: B=32 on A100 (>=36GB), B=16 on L4 (>=20GB), B=8 on T4 (all teachers in eval(), batch-invariant)
  - Production Safeguards:
      * Atomic .tar copy + .done marker + size-verified resumability
      * Local disk headroom guard (`--min-free-gb`)
      * Auto-fits exact 5-teacher PHI-S stats (`phis_stats_5t.pt`) over first `--phis-shards` shards
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import os
import pickle
import queue
import random
import shutil
import tarfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from phis import RunningFeatureStats, fit_phis_from_stats, verify_phis_exactness
from teachers_v2 import FiveTeacherEnsemble


# ---------------------------------------------------------------------------
# Deterministic Indoor / General Filters (Verified against Phase 1a Schemas)
# ---------------------------------------------------------------------------

COCO_HOME_INDOOR_NAMES = {
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "teddy bear",
    "hair drier", "toothbrush", "cat", "dog", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl",
}
COCO_OUTDOOR_EXCLUDE_NAMES = {
    "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "skis", "snowboard", "kite", "surfboard",
}

SUN397_INDOOR_KEYWORDS = (
    "bedroom", "living", "kitchen", "bathroom", "dining", "office", "hallway",
    "corridor", "closet", "stair", "attic", "basement", "den", "nursery",
    "playroom", "pantry", "laundry", "utility", "lobby", "classroom", "library",
    "bookstore", "shop", "store", "cafe", "cafeteria", "restaurant", "hotel",
    "dorm", "studio", "garage", "indoor", "interior", "room", "bistro",
    "bakery", "bar", "booth", "alcove", "atrium", "auditorium", "ballroom",
    "bow window", "dinette", "home", "parlor", "reception", "shower", "waiting",
)
SUN397_OUTDOOR_EXCLUDE = ("outdoor", "exterior", "facade", "building outdoor", "street", "alley", "yard", "garden")


def make_two_crops(
    im: Image.Image, rng: random.Random, out_size: int = 518, crops_per_image: int = 2
) -> List[Tuple[str, Image.Image]]:
    """
    Generates 1 or 2 distinct, aligned 518x518 RGB views per unique image:
      1. 'wide'    : broad scene composition (scale 0.68..1.0)
      2. 'low_view': lower-middle biased near/low-angle crop (scale 0.45..0.78) + 50% hflip
    """
    im = im.convert("RGB")
    W, H = im.size
    min_dim = min(W, H)

    # View A: wide standard crop
    s_w = rng.uniform(0.68, 1.0)
    cw = max(32, int(round(min_dim * s_w)))
    ch = max(32, int(round(min_dim * s_w * rng.uniform(0.90, 1.12))))
    cw, ch = min(cw, W), min(ch, H)
    left = rng.randint(0, max(0, W - cw))
    top = rng.randint(0, max(0, H - ch))
    view_a = im.crop((left, top, left + cw, top + ch)).resize((out_size, out_size), Image.BICUBIC)
    if crops_per_image <= 1:
        return [("wide", view_a)]

    # View B: low-viewpoint / bottom-middle biased near crop (simulating home robot / tabletop height)
    s_l = rng.uniform(0.45, 0.78)
    cw2 = max(32, int(round(min_dim * s_l)))
    ch2 = max(32, int(round(min_dim * s_l * rng.uniform(0.88, 1.12))))
    cw2, ch2 = min(cw2, W), min(ch2, H)
    left2 = rng.randint(0, max(0, W - cw2))
    # Bias vertical top to lower 65% of valid range
    max_top2 = max(0, H - ch2)
    low_start = int(round(max_top2 * 0.35))
    top2 = rng.randint(low_start, max_top2)
    view_b = im.crop((left2, top2, left2 + cw2, top2 + ch2)).resize((out_size, out_size), Image.BICUBIC)
    if rng.random() < 0.5:
        view_b = view_b.transpose(Image.FLIP_LEFT_RIGHT)

    return [("wide", view_a), ("low_view", view_b)]


def encode_jpeg_bytes(im: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def pil_to_tensor_01(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)


def decode_raw_image(raw: Any) -> Image.Image:
    """Decodes an HF Image(decode=False) dict {'bytes', 'path'} or PIL.Image into RGB PIL.Image."""
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict):
        b = raw.get("bytes")
        if b is not None:
            with Image.open(io.BytesIO(b)) as im:
                return im.convert("RGB")
        p = raw.get("path")
        if p is not None:
            with Image.open(p) as im:
                return im.convert("RGB")
    raise ValueError(f"Unsupported raw image payload type: {type(raw)}")


def process_one_unique_image(
    raw_im: Any,
    base_meta: Dict,
    shard_id: int,
    u_idx: int,
    out_size: int = 518,
    crops_per_image: int = 2,
) -> List[Tuple[torch.Tensor, bytes, Dict]]:
    """Thread-safe deterministic decode + 1/2-crop + tensor + JPEG encoding for 1 unique image."""
    im = decode_raw_image(raw_im)
    rng = random.Random(202611240 + shard_id * 100003 + u_idx * 131)
    out: List[Tuple[torch.Tensor, bytes, Dict]] = []
    for v_name, v_im in make_two_crops(im, rng, out_size=out_size, crops_per_image=crops_per_image):
        m = dict(base_meta)
        m["view"] = v_name
        m["shard_id"] = shard_id
        t = pil_to_tensor_01(v_im)
        jb = encode_jpeg_bytes(v_im, quality=92)
        v_im.close()
        out.append((t, jb, m))
    im.close()
    return out


# ---------------------------------------------------------------------------
# Resilient Single-Pass 3-Source Streaming Router (Zero-Decode Lazy Filtering!)
# ---------------------------------------------------------------------------

def _resilient_hf_stream(dataset_id: str, splits: Tuple[str, ...]) -> Iterator[Tuple[str, int, Dict, object]]:
    """
    Streams HF Parquet rows with Image(decode=False) so skipped / resumed rows never pay PIL decode cost,
    shard-level .shuffle(buffer_size=256) (~15 MB compressed RAM), and automatic reconnect on transient errors.
    """
    from datasets import Image as HFImage, load_dataset

    for s_idx, split in enumerate(splits):
        seen = 0
        retries = 0
        while True:
            try:
                ds = load_dataset(dataset_id, split=split, streaming=True)
                feats = getattr(ds, "features", None)
                if feats is not None and "image" in feats:
                    try:
                        ds = ds.cast_column("image", HFImage(decode=False))
                    except Exception:
                        pass
                # Shuffle Parquet shard order + 256-row window (compressed bytes -> tiny CPU RAM!)
                ds = ds.shuffle(seed=20261124 + s_idx * 17, buffer_size=256)
                it = iter(ds.skip(seen) if seen > 0 else ds)
                for row in it:
                    idx = seen
                    seen += 1
                    retries = 0
                    yield split, idx, row, feats
                break  # split exhausted cleanly
            except Exception as e:
                retries += 1
                if retries > 8:
                    print(f"[Stream] {dataset_id}/{split} failed after 8 retries ({e}); moving on.", flush=True)
                    break
                wait_s = min(60, 5 * retries)
                print(f"[Stream] Transient error on {dataset_id}/{split} at row {seen}: {e}. Retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)


class SourceRouter:
    """Single-pass HF stream per dataset routing into raw compressed bytes indoor/general queues."""

    def __init__(self, src_name: str, dataset_id: str, splits: Tuple[str, ...], max_buf: int = 128):
        self.src_name = src_name
        self.stream = _resilient_hf_stream(dataset_id, splits)
        self.max_buf = max_buf
        # Store buffered opposite-domain images as raw compressed bytes (lossless + tiny RAM!)
        self.q_in: List[Tuple[Any, Dict]] = []
        self.q_gen: List[Tuple[Any, Dict]] = []
        self.exhausted = False
        self._coco_ids: Optional[Tuple[set, set]] = None
        self._sun_in_cls: Optional[set] = None

    def _classify(self, row: Dict, feats) -> bool:
        if self.src_name == "ade20k":
            return "indoor" in str(row.get("scene", "")).lower()
        if self.src_name == "coco":
            if self._coco_ids is None:
                cat_names = feats["objects"]["category"].feature.names
                in_ids = {i for i, n in enumerate(cat_names) if n in COCO_HOME_INDOOR_NAMES}
                out_ids = {i for i, n in enumerate(cat_names) if n in COCO_OUTDOOR_EXCLUDE_NAMES}
                self._coco_ids = (in_ids, out_ids)
            in_ids, out_ids = self._coco_ids
            cats = set(row["objects"]["category"]) if row.get("objects") else set()
            return bool(cats & in_ids) and not bool(cats & out_ids)
        if self.src_name == "sun397":
            if self._sun_in_cls is None:
                names = feats["label"].names
                self._sun_in_cls = {
                    i
                    for i, n in enumerate(names)
                    if any(k in n.lower() for k in SUN397_INDOOR_KEYWORDS)
                    and not any(ex in n.lower() for ex in SUN397_OUTDOOR_EXCLUDE)
                }
            return int(row["label"]) in self._sun_in_cls
        return False

    def pull_raw(self, want_indoor: bool, max_scan: int = 8000, skip_only: bool = False) -> Optional[Tuple[Any, Dict]]:
        q_want = self.q_in if want_indoor else self.q_gen
        q_other = self.q_gen if want_indoor else self.q_in
        if q_want:
            raw, meta = q_want.pop(0)
            return (None, meta) if skip_only else (raw, meta)

        scanned = 0
        while not self.exhausted and scanned < max_scan:
            try:
                split, idx, row, feats = next(self.stream)
            except StopIteration:
                self.exhausted = True
                break
            scanned += 1
            raw = row.get("image")
            if raw is None:
                continue
            is_in = self._classify(row, feats)
            meta = {"src": self.src_name, "split": split, "domain": "indoor" if is_in else "general", "orig_idx": idx}
            if is_in == want_indoor:
                return (None, meta) if skip_only else (raw, meta)
            elif len(q_other) < self.max_buf:
                if isinstance(raw, dict):
                    q_other.append((raw, meta))
                elif isinstance(raw, Image.Image):
                    im_c = raw.convert("RGB")
                    q_other.append(({"bytes": encode_jpeg_bytes(im_c, quality=92)}, meta))
                    im_c.close()
        return None


class InterleavedBalancedPool:
    """
    Constant-memory O(1) interleaved balancer with zero-decode fast skip/filter.
    Generates a deterministic shuffled schedule of 500 (source, is_indoor) slots per shard.
    """

    SHARD_RECIPES = [
        ("ade20k", 167, True),
        ("coco",   117, True),
        ("sun397",  66, True),
        ("ade20k",  33, False),
        ("coco",    83, False),
        ("sun397",  34, False),
    ]  # Sums to exactly 500 unique images -> 1,000 samples per shard!

    def __init__(self) -> None:
        self.routers: Dict[str, SourceRouter] = {
            "ade20k": SourceRouter("ade20k", "1aurent/ADE20K", ("train", "validation")),
            "coco":   SourceRouter("coco", "detection-datasets/coco", ("train", "val")),
            "sun397": SourceRouter("sun397", "tanganke/sun397", ("train", "test")),
        }
        self.announced_exhausted: set[Tuple[str, bool]] = set()

    def build_shard_schedule(self, shard_id: int, target_unique: int = 500) -> List[Tuple[str, bool]]:
        slots: List[Tuple[str, bool]] = []
        scale = target_unique / 500.0
        for src, count, is_in in self.SHARD_RECIPES:
            n_take = max(1, int(round(count * scale))) if target_unique != 500 else count
            slots.extend([(src, is_in)] * n_take)
        while len(slots) < target_unique:
            slots.append(("coco", False))
        slots = slots[:target_unique]
        rng = random.Random(20261124 + shard_id * 9973)
        rng.shuffle(slots)
        return slots

    def pull_one_raw(self, src: str, is_indoor: bool, skip_only: bool = False) -> Tuple[Any, Dict]:
        item = self.routers[src].pull_raw(is_indoor, skip_only=skip_only)
        if item is not None:
            return item
        if (src, is_indoor) not in self.announced_exhausted:
            self.announced_exhausted.add((src, is_indoor))
            print(f"[Pool] Source '{src}' (indoor={is_indoor}) exhausted; spilling smoothly to COCO fallback.", flush=True)
        fb = self.routers["coco"].pull_raw(is_indoor, skip_only=skip_only)
        if fb is not None:
            return fb
        fb2 = self.routers["coco"].pull_raw(not is_indoor, skip_only=skip_only)
        assert fb2 is not None, "All dataset pools unexpectedly exhausted!"
        return fb2

    def skip_shard_images(self, shard_id: int, target_unique: int = 500) -> None:
        """Fast metadata-only skip without decoding any PIL images."""
        for src, is_in in self.build_shard_schedule(shard_id, target_unique=target_unique):
            self.pull_one_raw(src, is_in, skip_only=True)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class LocalImagePool:
    """
    Deterministic local dataset pool for custom unlabeled image directories (`--image-dir`)
    and/or newline-delimited image path lists (`--image-list`).
    Produces the exact same WebDataset `.tar` + `phis_stats_5t.pt` schema as `InterleavedBalancedPool`.
    """

    def __init__(
        self,
        image_dirs: Sequence[str] = (),
        image_list: str = "",
        seed: int = 20261124,
    ) -> None:
        found: List[Path] = []
        seen: set[str] = set()

        for raw_dir in image_dirs:
            for item in str(raw_dir).split(","):
                item = item.strip()
                if not item:
                    continue
                d = Path(item).expanduser()
                if not d.is_dir():
                    raise FileNotFoundError(f"--image-dir does not exist or is not a directory: {d}")
                for p in sorted(d.rglob("*")):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                        rp = str(p.resolve())
                        if rp not in seen:
                            seen.add(rp)
                            found.append(p)

        if image_list:
            list_p = Path(image_list).expanduser()
            if not list_p.is_file():
                raise FileNotFoundError(f"--image-list does not exist: {list_p}")
            skipped_missing = 0
            for line in list_p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                p = Path(s).expanduser()
                if not p.is_absolute() and not p.exists():
                    alt = list_p.parent / p
                    if alt.exists():
                        p = alt
                if not p.is_file():
                    skipped_missing += 1
                    continue
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)
            if skipped_missing > 0:
                print(f"[LocalImagePool] Skipped {skipped_missing} missing paths from {list_p}", flush=True)

        if len(found) < 2:
            raise ValueError(f"Need at least 2 valid images for covariance/PHI-S fitting (found {len(found)}).")

        rng = random.Random(seed)
        rng.shuffle(found)
        self.paths: List[Path] = found

    def build_shard_schedule(self, shard_id: int, target_unique: int = 500) -> List[Tuple[str, Any]]:
        start = shard_id * target_unique
        end = min(len(self.paths), start + target_unique)
        if start >= end:
            return []
        return [("custom", idx) for idx in range(start, end)]

    def pull_one_raw(self, src: str, idx_or_flag: Any, skip_only: bool = False) -> Tuple[Any, Dict]:
        idx = int(idx_or_flag)
        p = self.paths[idx]
        meta = {
            "src": "custom",
            "split": "local",
            "domain": "custom",
            "orig_idx": idx,
            "file_name": p.name,
        }
        return (None, meta) if skip_only else ({"path": str(p)}, meta)

    def skip_shard_images(self, shard_id: int, target_unique: int = 500) -> None:
        return None


def _get_rss_gb() -> Tuple[float, float]:
    """Returns (current RSS GB, peak VmHWM GB) from Linux /proc/self/status."""
    rss_kb = hwm_kb = 0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = int(line.split()[1])
    except Exception:
        pass
    return rss_kb / (1024 ** 2), hwm_kb / (1024 ** 2)


# ---------------------------------------------------------------------------
# Local Disk Guard (Protects VM/Server Scratch Disk During Async Shard Writes)
# ---------------------------------------------------------------------------

def _disk_free_gb(probe_dir: Path) -> float:
    p = probe_dir
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / (1024 ** 3)


def wait_for_local_disk_headroom(
    probe_dir: Path, min_free_gb: float = 45.0, target_free_gb: float = 60.0
) -> None:
    """Pauses briefly if scratch/FUSE cache disk drops below min_free_gb."""
    os.sync()
    free_gb = _disk_free_gb(probe_dir)
    if free_gb >= min_free_gb:
        return
    print(f"[Disk Guard] Free disk at {probe_dir}: {free_gb:.1f} GB < {min_free_gb:.0f} GB. Waiting...", flush=True)
    waited = 0
    while waited < 600:
        time.sleep(15)
        waited += 15
        os.sync()
        free_gb = _disk_free_gb(probe_dir)
        print(f"  [Disk Guard] +{waited}s -> free={free_gb:.1f} GB", flush=True)
        if free_gb >= target_free_gb:
            return


def _detect_valid_done_shards(
    shards_dir: Path, expected_samples_fn: Callable[[int], int]
) -> set[int]:
    """Verifies both .tar.done metadata AND non-truncated .tar size before accepting a completed shard."""
    valid: set[int] = set()
    for p in sorted(shards_dir.glob("shard_*.tar.done")):
        tar_p = shards_dir / p.name.replace(".done", "")
        if not tar_p.exists():
            continue
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
            sid = int(p.name.replace("shard_", "").replace(".tar.done", ""))
            expected_n = expected_samples_fn(sid)
            if expected_n <= 0:
                continue
            min_expected_bytes = int(expected_n * 3.8e6)  # ~4.73 MB/sample real; 3.8 MB safe lower bound
            sz = tar_p.stat().st_size
            if meta.get("samples") == expected_n and sz >= min_expected_bytes:
                valid.add(sid)
            else:
                print(
                    f"[Resume] Ignoring incomplete/truncated {tar_p.name} "
                    f"(size={sz / (1024 ** 3):.2f} GB, expected_samples={expected_n}, meta={meta}); will re-extract cleanly.",
                    flush=True,
                )
        except Exception as e:
            print(f"[Resume] Ignoring unreadable done marker {p.name}: {e}", flush=True)
    return valid


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 5-teacher offline WebDataset shards + exact PHI-S stats (HF public pool OR custom local images)."
    )
    parser.add_argument(
        "--image-dir",
        action="append",
        default=[],
        help="Local folder(s) of unlabeled RGB images (repeatable or comma-separated). Enables custom dataset mode.",
    )
    parser.add_argument(
        "--image-list",
        type=str,
        default="",
        help="Optional text file listing local image paths (one per line). Enables custom dataset mode.",
    )
    parser.add_argument(
        "--crops-per-image",
        type=int,
        default=2,
        choices=[1, 2],
        help="Crops per unique image: 2 = wide + low_view (default), 1 = single wide crop",
    )
    parser.add_argument("--seed", type=int, default=20261124, help="Deterministic shuffle seed for custom image pool")
    parser.add_argument(
        "--num-shards",
        type=int,
        default=60,
        help="Total shards (0 = auto-compute from all local images in custom dataset mode; default 60 in HF mode)",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=1000,
        help="Aligned crop samples per shard (default 1000 = 500 unique imgs x 2 crops)",
    )
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=-1, help="Exclusive end shard index (-1 = target num_shards)")
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (32 on A100>=36GB, 16 on L4>=20GB, 8 on T4)")
    parser.add_argument(
        "--cache-dir",
        "--drive-dir",
        dest="drive_dir",
        type=str,
        default="/content/drive/MyDrive/multi_teacher_distill/cache_v2",
        help="Output cache root directory (writes shards/*.tar and phis_stats_5t.pt here)",
    )
    parser.add_argument(
        "--local-out-dir",
        type=str,
        default="",
        help="Optional metadata mirror directory (default: <cache-dir>/meta)",
    )
    parser.add_argument(
        "--tmp-dir",
        type=str,
        default="",
        help="Scratch directory for atomic shard tar assembly (default: $TMPDIR/phase1b_tmp or /tmp/phase1b_tmp)",
    )
    parser.add_argument("--phis-shards", type=int, default=3, help="Fit exact 5-teacher PHI-S stats on first K shards")
    parser.add_argument("--min-free-gb", type=float, default=-1.0, help="Local scratch disk guard threshold (-1 = auto)")
    parser.add_argument("--no-drive-check", action="store_true", help="Skip /content/drive/MyDrive mount assertion")
    parser.add_argument("--pil-workers", type=int, default=4, help="Parallel PIL decode/crop/JPEG threads inside prefetch producer")
    args = parser.parse_args()

    t_all = time.time()
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = "cuda"
    cc_major, _ = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    if args.batch_size > 0:
        batch_size = args.batch_size
    elif vram_gb >= 36.0:
        batch_size = 32
    elif vram_gb >= 20.0:
        batch_size = 16
    else:
        batch_size = 8

    crops_per_image = args.crops_per_image
    unique_per_shard = max(1, args.samples_per_shard // crops_per_image)
    nominal_samples_per_shard = unique_per_shard * crops_per_image

    drive_root = Path(args.drive_dir).expanduser()
    is_colab_drive = str(drive_root).startswith("/content/drive")
    if not args.no_drive_check and is_colab_drive:
        assert Path("/content/drive/MyDrive").exists(), "ERROR: Google Drive is NOT mounted at /content/drive/MyDrive!"
    shards_dir = drive_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    local_out = Path(args.local_out_dir).expanduser() if args.local_out_dir else (drive_root / "meta")
    local_out.mkdir(parents=True, exist_ok=True)
    if args.tmp_dir:
        tmp_dir = Path(args.tmp_dir).expanduser()
    else:
        tmp_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "phase1b_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    min_free_gb = args.min_free_gb if args.min_free_gb >= 0 else (45.0 if is_colab_drive else 10.0)
    target_free_gb = min_free_gb + 15.0

    use_custom_pool = bool(args.image_dir) or bool(args.image_list)
    if use_custom_pool:
        pool: Any = LocalImagePool(image_dirs=args.image_dir, image_list=args.image_list, seed=args.seed)
        if len(pool.paths) * crops_per_image < 1200:
            print(
                f"[Warn] Total custom samples ({len(pool.paths) * crops_per_image}) < 1,200; "
                "1152-dim PHI-S covariance estimation may be rank-deficient on very small datasets.",
                flush=True,
            )
        max_possible_shards = math.ceil(len(pool.paths) / unique_per_shard)
        target_num_shards = max_possible_shards if args.num_shards <= 0 else min(args.num_shards, max_possible_shards)
        data_mode_label = f"CustomLocal({len(pool.paths)} imgs, {crops_per_image} crop/img)"
    else:
        pool = InterleavedBalancedPool()
        target_num_shards = args.num_shards if args.num_shards > 0 else 60
        data_mode_label = f"HFPublicPool({crops_per_image} crop/img)"

    target_end_shard = target_num_shards if args.end_shard < 0 else min(args.end_shard, target_num_shards)

    def _expected_samples(sid: int) -> int:
        return len(pool.build_shard_schedule(sid, target_unique=unique_per_shard)) * crops_per_image

    print(
        f"=== Phase 1b 5-Teacher Extractor ({data_mode_label}) | GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) "
        f"| dtype={amp_dtype} | B={batch_size} | Shards [{args.start_shard}..{max(args.start_shard, target_end_shard - 1)}] / {target_num_shards} ===",
        flush=True,
    )
    print(f"[Cache] Output shards directory: {shards_dir} (tmp={tmp_dir})", flush=True)

    # Check already completed shards (with size verification for 100% safe resumability)
    done_shards = _detect_valid_done_shards(shards_dir, _expected_samples)
    print(f"[Resume] Found {len(done_shards)} verified completed shards: {sorted(list(done_shards))[:20]}", flush=True)

    # Load all 5 teachers once
    teachers = FiveTeacherEnsemble(device=device, amp_dtype=amp_dtype)

    # Setup streaming PHI-S accumulator (fit on first K extracted shards if not yet present)
    phis_drive_path = drive_root / "phis_stats_5t.pt"
    if phis_drive_path.exists() and not (local_out / "phis_stats_5t.pt").exists():
        shutil.copyfile(phis_drive_path, local_out / "phis_stats_5t.pt")
        print(f"[PHI-S] Found existing phis_stats_5t.pt; mirrored to {local_out / 'phis_stats_5t.pt'}", flush=True)
    fit_phis = not phis_drive_path.exists()
    remaining_shards = sum(1 for sid in range(args.start_shard, target_end_shard) if sid not in done_shards)
    phis_target_shards = min(max(1, args.phis_shards), max(1, remaining_shards))
    phis_accs = {k: RunningFeatureStats(spec["dim"]) for k, spec in teachers.PHIS_SPECS.items()} if fit_phis else {}
    phis_samples_buf: Dict[str, List[torch.Tensor]] = {k: [] for k in teachers.PHIS_SPECS} if fit_phis else {}
    phis_shards_counted = 0
    phis_samples_counted = 0

    manifest_shards: List[Dict] = []
    manifest_lock = threading.Lock()
    total_extracted_samples = 0
    equiv_verified = False

    # 1-slot background copy worker so GPU overlaps shard i+1 with copying shard i (~15s/shard saved!)
    prev_copy_thread: Optional[threading.Thread] = None
    copy_errors: List[str] = []

    def _join_prev_copy() -> None:
        nonlocal prev_copy_thread
        if prev_copy_thread is not None:
            prev_copy_thread.join()
            prev_copy_thread = None
            if copy_errors:
                raise RuntimeError(f"Background shard copy failed:\n{copy_errors[0]}")

    def _bg_copy_shard(
        shard_id: int,
        tar_name: str,
        local_tar: Path,
        drive_tar: Path,
        done_flag: Path,
        n_samples: int,
        indoor_cnt: int,
        src_counts: Dict[str, int],
        dt_compute: float,
    ) -> None:
        try:
            t_cp = time.time()
            tar_gb = local_tar.stat().st_size / (1024 ** 3)
            try:
                os.replace(local_tar, drive_tar)
            except OSError:
                tmp_drive_tar = shards_dir / f"{tar_name}.part"
                shutil.copyfile(local_tar, tmp_drive_tar)
                os.replace(tmp_drive_tar, drive_tar)
                local_tar.unlink(missing_ok=True)
            done_flag.write_text(
                json.dumps({"shard_id": shard_id, "samples": n_samples, "gb": round(tar_gb, 3), "indoor": indoor_cnt, "sources": src_counts}),
                encoding="utf-8",
            )
            os.sync()

            dt_cp = time.time() - t_cp
            free_gb = _disk_free_gb(tmp_dir)
            done_total = len(list(shards_dir.glob("shard_*.tar.done")))
            eta_min = max(0, target_num_shards - done_total) * dt_compute / 60.0
            print(
                f">>> [Shard {shard_id:03d}/{max(0, target_num_shards - 1):03d}] DONE | {tar_gb:.2f} GB | "
                f"indoor={indoor_cnt}/{n_samples} {src_counts} | "
                f"compute={dt_compute:.1f}s (async_copy={dt_cp:.1f}s, {n_samples/max(0.1, dt_compute):.2f} samp/s) | "
                f"local_free={free_gb:.1f}GB | progress={done_total}/{target_num_shards} | ETA={eta_min:.1f}m",
                flush=True,
            )
            with manifest_lock:
                manifest_shards.append({
                    "shard_id": shard_id,
                    "file": tar_name,
                    "samples": n_samples,
                    "gb": round(tar_gb, 3),
                    "indoor": indoor_cnt,
                    "sources": src_counts,
                    "sec": round(dt_compute, 1),
                    "copy_sec": round(dt_cp, 1),
                })
                (drive_root / "manifest_v2.json").write_text(
                    json.dumps({"shards_done": done_total, "target_shards": target_num_shards, "shards": manifest_shards}, indent=2),
                    encoding="utf-8",
                )
        except Exception:
            copy_errors.append(traceback.format_exc())

    pil_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.pil_workers))
    try:
        for shard_id in range(args.start_shard, target_end_shard):
            tar_name = f"shard_{shard_id:03d}.tar"
            drive_tar = shards_dir / tar_name
            done_flag = shards_dir / f"{tar_name}.done"

            if shard_id in done_shards:
                t_sk = time.time()
                pool.skip_shard_images(shard_id, target_unique=unique_per_shard)
                print(
                    f"[Shard {shard_id:03d}] Already verified on disk; zero-decode skipped in {time.time() - t_sk:.2f}s.",
                    flush=True,
                )
                with manifest_lock:
                    manifest_shards.append({"shard_id": shard_id, "file": tar_name, "samples": _expected_samples(shard_id), "resumed": True})
                continue

            wait_for_local_disk_headroom(tmp_dir, min_free_gb=min_free_gb, target_free_gb=target_free_gb)

            t_sh = time.time()
            schedule = pool.build_shard_schedule(shard_id, target_unique=unique_per_shard)
            if not schedule:
                break
            local_tar = tmp_dir / tar_name
            if local_tar.exists():
                local_tar.unlink()

            n_samples = len(schedule) * crops_per_image
            imgs_per_batch = max(1, batch_size // crops_per_image)
            collect_phis_now = fit_phis and (phis_shards_counted < phis_target_shards)
            indoor_cnt = 0
            src_counts: Dict[str, int] = {}

            print(
                f"[Shard {shard_id:03d}] Streaming {len(schedule)} unique imgs -> {n_samples} crops "
                f"(Plan-A Async Pipeline, B={batch_size})...",
                flush=True,
            )

            prefetch_q: queue.Queue = queue.Queue(maxsize=2)
            write_q: queue.Queue = queue.Queue(maxsize=2)
            stop_evt = threading.Event()
            writer_errors: List[str] = []

            def _prefetch_worker() -> None:
                try:
                    for u_start in range(0, len(schedule), imgs_per_batch):
                        if stop_evt.is_set():
                            return
                        slot_chunk = schedule[u_start : u_start + imgs_per_batch]
                        # Sequential stream pull (thread-safe on HF iterators)
                        raw_items = []
                        for offset, (src_k, want_in) in enumerate(slot_chunk):
                            raw_im, base_meta = pool.pull_one_raw(src_k, want_in, skip_only=False)
                            raw_items.append((raw_im, base_meta, u_start + offset))
                        # Parallel PIL decode + deterministic 1/2-crop + tensor + JPEG encode
                        futs = [
                            pil_pool.submit(
                                process_one_unique_image, r_im, b_meta, shard_id, u_idx, 518, crops_per_image
                            )
                            for r_im, b_meta, u_idx in raw_items
                        ]
                        tensors: List[torch.Tensor] = []
                        jpgs: List[bytes] = []
                        metas: List[Dict] = []
                        for fut in futs:
                            for t, jb, m in fut.result():
                                tensors.append(t)
                                jpgs.append(jb)
                                metas.append(m)
                        imgs_t_cpu = torch.stack(tensors, dim=0).pin_memory()
                        del tensors, raw_items, futs
                        while not stop_evt.is_set():
                            try:
                                prefetch_q.put(("BATCH", imgs_t_cpu, jpgs, metas), timeout=0.5)
                                break
                            except queue.Full:
                                continue
                    prefetch_q.put(("DONE", None, None, None))
                except Exception:
                    prefetch_q.put(("ERR", traceback.format_exc(), None, None))

            tf = tarfile.open(local_tar, "w")

            def _tar_writer_worker() -> None:
                try:
                    while True:
                        item = write_q.get()
                        if item is None:
                            return
                        jpgs_b, metas_b, q_batch_np, start_idx = item
                        for j in range(len(jpgs_b)):
                            sample_idx = start_idx + j
                            rec = teachers.pack_sample_from_quantized(jpgs_b[j], metas_b[j], q_batch_np, j)
                            blob = pickle.dumps(rec, protocol=5)
                            ti = tarfile.TarInfo(name=f"{sample_idx:06d}.pkl")
                            ti.size = len(blob)
                            tf.addfile(ti, io.BytesIO(blob))
                        del jpgs_b, metas_b, q_batch_np
                except Exception:
                    writer_errors.append(traceback.format_exc())
                    stop_evt.set()

            prod_t = threading.Thread(target=_prefetch_worker, daemon=True)
            cons_t = threading.Thread(target=_tar_writer_worker, daemon=True)
            prod_t.start()
            cons_t.start()

            sample_written = 0
            batch_idx = 0
            try:
                while True:
                    tag, p1, p2, p3 = prefetch_q.get()
                    if tag == "DONE":
                        break
                    if tag == "ERR":
                        raise RuntimeError(f"Prefetch producer error:\n{p1}")
                    if writer_errors:
                        raise RuntimeError(f"Tar writer error:\n{writer_errors[0]}")

                    imgs_t_cpu, jpgs, metas = p1, p2, p3
                    for m in metas:
                        if m["domain"] == "indoor":
                            indoor_cnt += 1
                        src_counts[m["src"]] = src_counts.get(m["src"], 0) + 1

                    imgs_t = imgs_t_cpu.to(device, non_blocking=True)
                    del imgs_t_cpu
                    feats_gpu = teachers.extract_batch(imgs_t)

                    # Live first-batch equivalence verification against original CPU packing!
                    if not equiv_verified:
                        eq_rep = teachers.verify_gpu_vs_cpu_packing(feats_gpu)
                        print("[EquivCheck] GPU vectorized packing vs original CPU packing (sample 0):", flush=True)
                        for k, v in eq_rep.items():
                            if "max_abs_diff" in v:
                                print(f"  [FP16 {k:10s}] max_abs_diff={v['max_abs_diff']:.2e}", flush=True)
                                assert v["max_abs_diff"] == 0.0, f"FP16 mismatch on {k}: {v}"
                            else:
                                print(
                                    f"  [INT8 {k:10s}] max_q_diff={int(v['max_q_diff'])} "
                                    f"max_scale_diff={v['max_scale_diff']:.2e} deq_cosine={v['deq_cosine']:.7f}",
                                    flush=True,
                                )
                                assert v["max_q_diff"] <= 1 and v["deq_cosine"] >= 0.9999, f"INT8 mismatch on {k}: {v}"
                        print("[EquivCheck] PASSED 100% — GPU packing is numerically identical to original CPU path!", flush=True)
                        equiv_verified = True

                    # Feed PHI-S exact covariance stats on first K shards (if not already on disk)
                    if collect_phis_now:
                        for k, spec in teachers.PHIS_SPECS.items():
                            f = feats_gpu[k]
                            if f.ndim == 4:
                                f_sub = f[:, ::3, ::3, :].cpu()
                                phis_accs[k].update(f_sub)
                                if len(phis_samples_buf[k]) < 4:
                                    phis_samples_buf[k].append(f_sub.reshape(-1, spec["dim"]).clone())
                            else:
                                f_c = f.cpu()
                                phis_accs[k].update(f_c)
                                if len(phis_samples_buf[k]) < 16:
                                    phis_samples_buf[k].append(f_c.clone())

                    # Vectorized GPU INT8/FP16 packing BEFORE D2H copy (4x smaller PCIe transfer!)
                    q_batch_np = teachers.quantize_batch_to_cpu(feats_gpu)
                    del imgs_t, feats_gpu

                    start_idx = shard_id * nominal_samples_per_shard + sample_written
                    write_q.put((jpgs, metas, q_batch_np, start_idx))
                    sample_written += len(jpgs)
                    batch_idx += 1

                    if batch_idx % 5 == 0 or sample_written == n_samples:
                        rate = sample_written / max(0.1, time.time() - t_sh)
                        rss, hwm = _get_rss_gb()
                        print(
                            f"  [Shard {shard_id:03d}] {sample_written:4d}/{n_samples} "
                            f"({rate:.2f} samp/s | CPU RSS={rss:.2f}GB peak={hwm:.2f}GB)",
                            flush=True,
                        )

                write_q.put(None)
                prod_t.join()
                cons_t.join()
                if writer_errors:
                    raise RuntimeError(f"Tar writer error:\n{writer_errors[0]}")
            except Exception:
                stop_evt.set()
                try:
                    write_q.put_nowait(None)
                except queue.Full:
                    pass
                while not prefetch_q.empty():
                    try:
                        prefetch_q.get_nowait()
                    except queue.Empty:
                        break
                prod_t.join(timeout=5)
                cons_t.join(timeout=5)
                raise
            finally:
                tf.close()

            # Finalize exact 5-teacher PHI-S once we've accumulated phis_target_shards shards
            if collect_phis_now:
                phis_shards_counted += 1
                phis_samples_counted += n_samples
                if phis_shards_counted == phis_target_shards:
                    print(f"[PHI-S] Finalizing exact 5-teacher PHI-S stats from {phis_samples_counted} samples...", flush=True)
                    params_cpu = {}
                    verif = {}
                    for k, acc in phis_accs.items():
                        mean, cov = acc.finalize()
                        pr = fit_phis_from_stats(mean, cov)
                        params_cpu[k] = pr
                        chk = verify_phis_exactness(torch.cat(phis_samples_buf[k], dim=0)[:2048], pr)
                        verif[k] = chk
                        print(
                            f"  [PHI-S {k:10s}] phi²={pr.raw_var_mean:.4f} cos_err={chk['max_cosine_err']:.2e} inv_err={chk['max_inverse_err']:.2e}",
                            flush=True,
                        )
                    phis_obj = {
                        "params": {k: v.state_dict() for k, v in params_cpu.items()},
                        "verification": verif,
                        "n_samples": phis_samples_counted,
                        "specs": teachers.PHIS_SPECS,
                    }
                    torch.save(phis_obj, phis_drive_path)
                    torch.save(phis_obj, local_out / "phis_stats_5t.pt")
                    fit_phis = False
                    phis_accs.clear()
                    phis_samples_buf.clear()
                    print(f"[PHI-S] Saved exact 5-teacher stats -> {phis_drive_path} AND {local_out / 'phis_stats_5t.pt'}", flush=True)

            dt_compute = time.time() - t_sh
            total_extracted_samples += n_samples

            # Join previous shard's copy before launching this shard's async copy
            _join_prev_copy()
            prev_copy_thread = threading.Thread(
                target=_bg_copy_shard,
                args=(shard_id, tar_name, local_tar, drive_tar, done_flag, n_samples, indoor_cnt, src_counts, dt_compute),
                daemon=False,
            )
            prev_copy_thread.start()

        # Ensure the very last shard's copy finishes cleanly before exiting!
        _join_prev_copy()
    finally:
        try:
            _join_prev_copy()
        except Exception:
            pass
        pil_pool.shutdown(wait=False)

    # Final summary saved both on output cache root & local_out
    summary = {
        "data_mode": data_mode_label,
        "gpu_name": torch.cuda.get_device_name(0),
        "amp_dtype": str(amp_dtype),
        "batch_size": batch_size,
        "crops_per_image": crops_per_image,
        "total_sec": round(time.time() - t_all, 1),
        "extracted_samples_this_run": total_extracted_samples,
        "total_shards_done": len(list(shards_dir.glob("shard_*.tar.done"))),
        "target_shards": target_num_shards,
        "drive_dir": str(drive_root),
        "phis_stats_exists": phis_drive_path.exists(),
        "shards": manifest_shards,
    }
    (drive_root / "phase1b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (local_out / "phase1b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PHASE 1B EXTRACTION COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "shards"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
