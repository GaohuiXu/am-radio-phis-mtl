"""
Phase 2 Anti-IO-Trap Stage-1 Multi-Teacher Distillation Trainer (60-Shard WebDataset Cache).

Solves the 284 GB Google DriveFS cold-read I/O bottleneck with two automatic modes:
  1. `stripped_local` (default for 3T v1.1, ~166 GB):
       Streams Drive shards 000..059 ONCE, stripping inactive teacher keys to `/tmp/stage1_local_cache/`,
       auto-falling back to `rolling_window` if stripped cache exceeds 85% of free `/tmp` disk,
       then runs epochs 2..E at full local SSD speed.
  2. `rolling_window` (for 4T/5T v1.2 & multi-arm sessions, auto-sized <= 72% free `/tmp`):
       Downloads a window of Drive shards (e.g., 30 shards ~142 GB) to `/tmp/stage1_win/` stripping
       unused keys, trains ALL `--arms` on that window for `K` local passes before swapping
       windows (snake traversal saves extra downloads, ending with a full-60k low-LR annealing sweep).
       Offloads inactive arm states/optimizers to CPU RAM so multi-arm window sharing never OOMs.

Data & Alignment Guarantees:
  - Threaded batched tar-member prefetcher: JPEG decode + numpy stack -> pinned CPU -> GPU H2D
  - GPU-side `dequantize_int8_per_token` + `PHISParams.forward`
  - CRITICAL: NO random horizontal flip on cached spatial teacher grids;
    multi-resolution resize `[256, 320, 384]` + mild RGB brightness/contrast jitter `[0.92, 1.08]` only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import multiprocessing
import os
import pickle
import queue
import random
import re
import shutil
import tarfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from phis import PHISParams
from student_radio_v2 import (
    FEATURE_SPECS_V2,
    RADIOStage1ModelV2,
    TEACHER_PRESETS,
    _strip_compile_prefix,
    compute_stage1_losses_v2,
    get_preset_config,
    get_required_pickle_keys,
    measure_teacher_backbone_grads_v2,
    save_stage1_v2_ckpt,
)
from teachers_v2 import dequantize_int8_per_token


# Conservative per-sample byte estimates for cache_v2 .pkl keys (used for auto disk planning)
_KEY_BYTES_EST: Dict[str, int] = {
    "jpg": 78_000,
    "meta": 512,
    "siglip_sum": 2_304,
    "dino_cls": 2_048,
    "dsine_nrm": 13_824,
    "siglip_pat_q": 839_808,
    "siglip_pat_s": 1_458,
    "dino_pat_q": 1_401_856,
    "dino_pat_s": 2_738,
    "dino_mid_q": 1_401_856,
    "dino_mid_s": 2_738,
    "dav2_pat_q": 589_824,
    "dav2_pat_s": 4_608,
    "sam_pat_q": 589_824,
    "sam_pat_s": 4_608,
    "dsine_pat_q": 147_456,
    "dsine_pat_s": 4_608,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_sys_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / (1024.0 ** 2)
    except Exception:
        pass
    return 16.0


def _disk_free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def resolve_phis_stats_path(phis_stats_arg: str, drive_dir: Path) -> Path:
    candidates = []
    if phis_stats_arg:
        candidates.append(Path(phis_stats_arg).expanduser())
    candidates.extend([
        drive_dir / "phis_stats_5t.pt",
        Path("/content/phis_stats_5t.pt"),
        Path("v1_runs/phase1b/phis_stats_5t.pt"),
    ])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find phis_stats_5t.pt in any of: {[str(c) for c in candidates]}")


def discover_shards(drive_dir: Path, start_shard: int = 0, end_shard: int = 0) -> List[Tuple[int, Path, int]]:
    """Return sorted list of `(shard_id, tar_path, n_samples)` under `drive_dir/shards`.
    When `end_shard <= 0`, automatically discovers all valid `shard_*.tar` with `sid >= start_shard`.
    """
    shards_dir = drive_dir / "shards"
    if not shards_dir.exists():
        raise FileNotFoundError(f"Shards directory not found: {shards_dir}")

    if end_shard > 0:
        cand_sids = list(range(start_shard, end_shard))
    else:
        cand_sids = []
        for p in sorted(shards_dir.glob("shard_*.tar")):
            m = re.fullmatch(r"shard_(\d+)\.tar", p.name)
            if m:
                sid = int(m.group(1))
                if sid >= start_shard:
                    cand_sids.append(sid)
        cand_sids.sort()

    found: List[Tuple[int, Path, int]] = []
    for sid in cand_sids:
        tar_p = shards_dir / f"shard_{sid:03d}.tar"
        if not tar_p.exists() or tar_p.stat().st_size == 0:
            continue
        done_p = shards_dir / f"shard_{sid:03d}.tar.done"
        n_samp = 1000
        if done_p.exists():
            try:
                meta = json.loads(done_p.read_text(encoding="utf-8"))
                n_samp = int(meta.get("samples", 1000))
            except Exception:
                n_samp = 1000
        found.append((sid, tar_p, n_samp))

    if not found:
        end_lbl = str(end_shard) if end_shard > 0 else "auto"
        raise FileNotFoundError(f"No valid shard_XXX.tar files found in {shards_dir} for [{start_shard}..{end_lbl})")
    return found


def resolve_optional_mirror_dir(target_dir: str, out_root: Path) -> Optional[Path]:
    """Resolve optional checkpoint mirror directory for both Colab Drive and standard Linux servers."""
    if not target_dir:
        return None
    if str(target_dir).startswith("/content/drive") and not Path("/content/drive/MyDrive").exists():
        return None
    p = Path(target_dir).expanduser()
    try:
        if p.resolve() == out_root.resolve():
            return None
    except Exception:
        pass
    p.mkdir(parents=True, exist_ok=True)
    return p


def estimate_stripped_shard_bytes(kept_keys: Tuple[str, ...], samples_per_shard: int = 1000) -> int:
    per_sample = sum(_KEY_BYTES_EST.get(k, 4096) for k in kept_keys)
    # Add ~2% for pickle framing + 512-byte tar headers
    return int(per_sample * samples_per_shard * 1.02)


def _decode_jpg_uint8(jpg_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpg_bytes)) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


def _get_needed_sample_keys(active_keys: Tuple[str, ...]) -> Tuple[str, ...]:
    """Return exact sample dict keys needed in CPU RAM for `active_keys`."""
    keys: List[str] = ["jpg"]
    for k in active_keys:
        spec = FEATURE_SPECS_V2[k]
        if spec["storage"] == "fp16":
            keys.append(k)
        else:
            keys.append(f"{k}_q")
            keys.append(f"{k}_s")
    return tuple(keys)


def _choose_loader_workers(num_shards: int) -> Tuple[int, int, int]:
    """Return `(num_workers, prefetch_factor, total_shuffle_buf)` sized for host RAM."""
    ram_gb = _get_sys_ram_gb()
    if ram_gb < 32.0:
        return (min(2, num_shards) if num_shards >= 2 else 0), 1, 256
    divs, cap = ((6, 5, 4), 5) if ram_gb >= 64.0 else ((4, 3, 5), 4)
    nw = 0 if num_shards < 2 else next((d for d in divs if num_shards % d == 0), min(cap, num_shards))
    return nw, 2, 1024


def _max_rolling_window_shards(free_tmp: int, est_shard_bytes: int) -> Tuple[int, bool]:
    """Return `(max_win_shards, ram_capped)` keeping windows within 55% /tmp and 60% host RAM (>=48GB VMs)."""
    sys_ram_bytes = int(_get_sys_ram_gb() * (1024 ** 3))
    win_budget_bytes = int(0.55 * free_tmp)
    ram_capped = False
    if sys_ram_bytes >= 48 * (1024 ** 3):
        ram_budget_bytes = int(0.60 * sys_ram_bytes)
        if ram_budget_bytes < win_budget_bytes:
            win_budget_bytes = ram_budget_bytes
            ram_capped = True
    max_win_shards = max(1, win_budget_bytes // max(1, est_shard_bytes))
    return max_win_shards, ram_capped


def _estimate_pass_steps(num_shards: int, samples_per_shard: int, batch_size: int) -> int:
    """Match actual batch count yielded across DataLoader workers with per-worker drop_last."""
    nw, _, _ = _choose_loader_workers(num_shards)
    if nw <= 1:
        return max(1, (num_shards * samples_per_shard) // batch_size)
    return max(
        1,
        sum(((len(range(wid, num_shards, nw)) * samples_per_shard) // batch_size) for wid in range(nw)),
    )


def _pack_batch_cpu(
    batch_records: List[Dict[str, Any]],
    active_keys: Tuple[str, ...],
    decode_pool: concurrent.futures.ThreadPoolExecutor,
    pin_memory: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Parallel JPEG decode + single-copy preallocated numpy stack -> CPU tensors."""
    b_sz = len(batch_records)
    rgb_list = list(decode_pool.map(_decode_jpg_uint8, (r["jpg"] for r in batch_records)))
    h, w, c = rgb_list[0].shape
    imgs_arr = np.empty((b_sz, c, h, w), dtype=np.uint8)
    for i, rgb in enumerate(rgb_list):
        imgs_arr[i] = rgb.transpose(2, 0, 1)
    imgs_u8 = torch.from_numpy(imgs_arr)
    if pin_memory:
        imgs_u8 = imgs_u8.pin_memory()

    targets: Dict[str, torch.Tensor] = {}
    for k in active_keys:
        spec = FEATURE_SPECS_V2[k]
        field_names = (k,) if spec["storage"] == "fp16" else (f"{k}_q", f"{k}_s")
        for fn in field_names:
            s0 = batch_records[0][fn]
            arr = np.empty((b_sz, *s0.shape), dtype=s0.dtype)
            for i, rec in enumerate(batch_records):
                arr[i] = rec[fn]
            t = torch.from_numpy(arr)
            if pin_memory:
                t = t.pin_memory()
            targets[fn] = t

    return imgs_u8, targets


class _LocalTarBatchDataset(torch.utils.data.IterableDataset):
    """
    Picklable multi-worker local `.tar` shard streaming dataset.
    Shards are deterministically shuffled across epochs and striped across DataLoader workers
    so tar unpickling + JPEG decoding parallelize across CPU cores without GIL contention.
    """

    def __init__(
        self,
        shard_items: Sequence[Tuple[int, Path]],
        active_keys: Tuple[str, ...],
        batch_size: int,
        seed: int,
        shuffle_shards: bool = True,
        total_shuffle_buf: int = 1024,
        drop_last: bool = True,
        jpeg_threads: int = 2,
    ):
        super().__init__()
        self.shard_items = [(int(sid), str(p)) for sid, p in shard_items]
        self.active_keys = tuple(active_keys)
        self.needed_keys = _get_needed_sample_keys(self.active_keys)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle_shards = bool(shuffle_shards)
        self.total_shuffle_buf = int(total_shuffle_buf)
        self.drop_last = bool(drop_last)
        self.jpeg_threads = max(1, int(jpeg_threads))

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        winfo = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if winfo is None else (winfo.id, winfo.num_workers)

        shards = list(self.shard_items)
        if self.shuffle_shards:
            random.Random(self.seed).shuffle(shards)
        my_shards = shards[wid::nw]
        if not my_shards:
            return

        buf_sz = max(self.batch_size * 2, self.total_shuffle_buf // max(1, nw))
        rng = random.Random(self.seed + 1337 + wid * 97)
        buf: List[Dict[str, Any]] = []
        cur_batch: List[Dict[str, Any]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.jpeg_threads) as pool:
            for _, tar_path in my_shards:
                with tarfile.open(tar_path, "r|", bufsize=4 * 1024 * 1024) as rtf:
                    for member in rtf:
                        if not member.isfile():
                            continue
                        fobj = rtf.extractfile(member)
                        if fobj is None:
                            continue
                        rec = pickle.loads(fobj.read())
                        s_rec = {k: rec[k] for k in self.needed_keys if k in rec}
                        buf.append(s_rec)
                        if len(buf) >= buf_sz:
                            j = rng.randrange(len(buf))
                            buf[j], buf[-1] = buf[-1], buf[j]
                            cur_batch.append(buf.pop())
                            if len(cur_batch) == self.batch_size:
                                yield _pack_batch_cpu(cur_batch, self.active_keys, pool, pin_memory=False)
                                cur_batch = []

            rng.shuffle(buf)
            for s_rec in buf:
                cur_batch.append(s_rec)
                if len(cur_batch) == self.batch_size:
                    yield _pack_batch_cpu(cur_batch, self.active_keys, pool, pin_memory=False)
                    cur_batch = []
            if cur_batch and not self.drop_last:
                yield _pack_batch_cpu(cur_batch, self.active_keys, pool, pin_memory=False)


class ShardedTarPrefetcher:
    """
    Bounded multi-threaded prefetcher streaming `.tar` shards sequentially through an
    in-RAM shuffle buffer (breaking `(wide, low_view)` crop pairs) and decoding JPEGs in parallel.
    Optionally writes stripped shards on-the-fly (`strip_dst_dir`) during single-pass caching.
    """

    def __init__(
        self,
        shard_items: Sequence[Tuple[int, Path]],
        active_keys: Tuple[str, ...],
        kept_pkl_keys: Tuple[str, ...],
        batch_size: int,
        seed: int,
        shuffle_shards: bool = True,
        shuffle_buf_size: int = 0,
        drop_last: bool = True,
        decode_workers: int = 6,
        strip_dst_dir: Optional[Path] = None,
        strip_min_free_bytes: int = 0,
    ):
        self.shard_items = list(shard_items)
        if shuffle_shards:
            random.Random(seed).shuffle(self.shard_items)
        self.active_keys = active_keys
        self.kept_pkl_keys = kept_pkl_keys
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = drop_last
        self.decode_workers = max(1, int(decode_workers))
        self.strip_dst_dir = strip_dst_dir
        self.strip_min_free_bytes = int(strip_min_free_bytes)
        self.strip_aborted = False
        self.stripped_bytes_written = 0

        if shuffle_buf_size <= 0:
            ram_gb = _get_sys_ram_gb()
            self.shuffle_buf_size = 1024 if ram_gb >= 32.0 else 256
        else:
            self.shuffle_buf_size = int(shuffle_buf_size)

        self.pin_memory = False
        self._stop_evt = threading.Event()
        self._raw_q: queue.Queue = queue.Queue(maxsize=3)
        self._ready_q: queue.Queue = queue.Queue(maxsize=2)
        self._prod_thread: Optional[threading.Thread] = None
        self._dec_thread: Optional[threading.Thread] = None

    def _tar_reader_worker(self) -> None:
        rng = random.Random(self.seed + 1337)
        buf: List[Dict[str, Any]] = []
        cur_batch: List[Dict[str, Any]] = []
        kept_set = set(self.kept_pkl_keys)

        def _emit_batch(batch_list: List[Dict[str, Any]]) -> bool:
            while not self._stop_evt.is_set():
                try:
                    self._raw_q.put(("BATCH", batch_list), timeout=0.5)
                    return True
                except queue.Full:
                    continue
            return False

        try:
            for sid, tar_path in self.shard_items:
                if self._stop_evt.is_set():
                    return

                write_tf: Optional[tarfile.TarFile] = None
                dst_part: Optional[Path] = None
                dst_final: Optional[Path] = None
                dst_done: Optional[Path] = None
                shard_samples = 0

                if self.strip_dst_dir is not None and not self.strip_aborted:
                    dst_final = self.strip_dst_dir / f"shard_{sid:03d}.tar"
                    dst_done = self.strip_dst_dir / f"shard_{sid:03d}.tar.done"
                    if not (dst_final.exists() and dst_done.exists()):
                        free_now = _disk_free_bytes(self.strip_dst_dir)
                        if free_now < self.strip_min_free_bytes:
                            self.strip_aborted = True
                            print(
                                f"[CacheGuard] /tmp free {free_now / 1e9:.1f} GB < threshold "
                                f"{self.strip_min_free_bytes / 1e9:.1f} GB; pausing local mirror for remaining shards.",
                                flush=True,
                            )
                        else:
                            dst_part = self.strip_dst_dir / f".shard_{sid:03d}.tar.part"
                            dst_part.unlink(missing_ok=True)
                            write_tf = tarfile.open(dst_part, "w", bufsize=4 * 1024 * 1024)

                try:
                    with tarfile.open(tar_path, "r|", bufsize=4 * 1024 * 1024) as rtf:
                        for member in rtf:
                            if self._stop_evt.is_set():
                                break
                            if not member.isfile():
                                continue
                            fobj = rtf.extractfile(member)
                            if fobj is None:
                                continue
                            rec = pickle.loads(fobj.read())
                            s_rec = {k: rec[k] for k in kept_set if k in rec} if len(rec) > len(kept_set) else rec
                            shard_samples += 1

                            if write_tf is not None:
                                blob = pickle.dumps(s_rec, protocol=5)
                                ti = tarfile.TarInfo(name=member.name)
                                ti.size = len(blob)
                                write_tf.addfile(ti, io.BytesIO(blob))

                            buf.append(s_rec)
                            if len(buf) >= self.shuffle_buf_size:
                                j = rng.randrange(len(buf))
                                buf[j], buf[-1] = buf[-1], buf[j]
                                cur_batch.append(buf.pop())
                                if len(cur_batch) == self.batch_size:
                                    if not _emit_batch(cur_batch):
                                        cur_batch = []
                                        break
                                    cur_batch = []
                finally:
                    if write_tf is not None:
                        write_tf.close()
                        if (
                            not self._stop_evt.is_set()
                            and dst_part is not None
                            and dst_final is not None
                            and dst_done is not None
                            and dst_part.exists()
                        ):
                            sz = dst_part.stat().st_size
                            os.replace(dst_part, dst_final)
                            _atomic_write_text(
                                dst_done,
                                json.dumps({"shard_id": sid, "samples": shard_samples, "bytes": sz}),
                            )
                            self.stripped_bytes_written += sz
                        elif dst_part is not None:
                            dst_part.unlink(missing_ok=True)

            # Drain remaining shuffle buffer
            if not self._stop_evt.is_set():
                rng.shuffle(buf)
                for s_rec in buf:
                    cur_batch.append(s_rec)
                    if len(cur_batch) == self.batch_size:
                        if not _emit_batch(cur_batch):
                            cur_batch = []
                            break
                        cur_batch = []
                if cur_batch and not self.drop_last and not self._stop_evt.is_set():
                    _emit_batch(cur_batch)

            self._raw_q.put(("DONE", None))
        except Exception:
            self._raw_q.put(("ERR", traceback.format_exc()))

    def _decode_worker(self) -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.decode_workers) as pool:
            try:
                while not self._stop_evt.is_set():
                    tag, payload = self._raw_q.get()
                    if tag == "DONE":
                        self._ready_q.put(("DONE", None))
                        return
                    if tag == "ERR":
                        self._ready_q.put(("ERR", payload))
                        return
                    packed = _pack_batch_cpu(payload, self.active_keys, pool, self.pin_memory)
                    del payload
                    while not self._stop_evt.is_set():
                        try:
                            self._ready_q.put(("BATCH", packed), timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except Exception:
                self._ready_q.put(("ERR", traceback.format_exc()))

    def start(self) -> "ShardedTarPrefetcher":
        self._prod_thread = threading.Thread(target=self._tar_reader_worker, daemon=True)
        self._dec_thread = threading.Thread(target=self._decode_worker, daemon=True)
        self._prod_thread.start()
        self._dec_thread.start()
        return self

    def next_batch(self) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        tag, payload = self._ready_q.get()
        if tag == "DONE":
            return None
        if tag == "ERR":
            raise RuntimeError(f"Prefetcher failure:\n{payload}")
        return payload

    def close(self) -> None:
        self._stop_evt.set()
        for q_obj in (self._raw_q, self._ready_q):
            while not q_obj.empty():
                try:
                    q_obj.get_nowait()
                except queue.Empty:
                    break
        if self._prod_thread is not None:
            self._prod_thread.join(timeout=5)
        if self._dec_thread is not None:
            self._dec_thread.join(timeout=5)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        self.start()
        try:
            while True:
                item = self.next_batch()
                if item is None:
                    break
                yield item
        finally:
            self.close()


def _copy_file_chunked_no_sendfile(src: Path, dst: Path, chunk_bytes: int = 8 * 1024 * 1024) -> None:
    """Copy file via explicit chunked readinto/write (avoids os.sendfile on Drive FUSE) and advise DONTNEED on source."""
    buf = bytearray(chunk_bytes)
    mv = memoryview(buf)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        while True:
            n = fsrc.readinto(buf)
            if not n:
                break
            fdst.write(mv[:n])
        try:
            os.posix_fadvise(fsrc.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass


def _strip_one_shard_worker(
    sid: int,
    src_tar_str: str,
    dst_dir_str: str,
    kept_keys: Tuple[str, ...],
) -> Tuple[int, str, int, int]:
    """Worker process: stream one Drive `.tar` shard, keep only `kept_keys`, write atomic `.tar` + `.done`."""
    src_tar = Path(src_tar_str)
    dst_dir = Path(dst_dir_str)
    dst_tar = dst_dir / f"shard_{sid:03d}.tar"
    dst_done = dst_dir / f"shard_{sid:03d}.tar.done"
    dst_part = dst_dir / f".shard_{sid:03d}.tar.part"
    kept_set = set(kept_keys)
    is_raw_copy = set(_KEY_BYTES_EST.keys()).issubset(kept_set)

    for attempt in range(3):
        dst_part.unlink(missing_ok=True)
        n_samp = 0
        try:
            # Fast path when all 5-teacher keys are kept (e.g. Sessions 2 & 5): skip pickle decode/re-encode.
            if is_raw_copy:
                _copy_file_chunked_no_sendfile(src_tar, dst_part)
                n_samp = 1000
                src_done = Path(f"{src_tar}.done")
                if src_done.exists():
                    try:
                        n_samp = int(json.loads(src_done.read_text(encoding="utf-8")).get("samples", 1000))
                    except Exception:
                        n_samp = 1000
            else:
                with tarfile.open(src_tar, "r|", bufsize=4 * 1024 * 1024) as rtf, tarfile.open(
                    dst_part, "w", bufsize=4 * 1024 * 1024
                ) as wtf:
                    for member in rtf:
                        if not member.isfile():
                            continue
                        fobj = rtf.extractfile(member)
                        if fobj is None:
                            continue
                        rec = pickle.loads(fobj.read())
                        s_rec = {k: rec[k] for k in kept_set if k in rec}
                        blob = pickle.dumps(s_rec, protocol=5)
                        ti = tarfile.TarInfo(name=member.name)
                        ti.size = len(blob)
                        wtf.addfile(ti, io.BytesIO(blob))
                        n_samp += 1

            sz = dst_part.stat().st_size
            os.replace(dst_part, dst_tar)
            _atomic_write_text(dst_done, json.dumps({"shard_id": sid, "samples": n_samp, "bytes": sz}))
            return sid, str(dst_tar), n_samp, sz
        except OSError as exc:
            dst_part.unlink(missing_ok=True)
            if attempt < 2:
                print(
                    f"  [CacheStrip] Transient OSError on shard_{sid:03d} (attempt {attempt + 1}/3): {exc}; retrying...",
                    flush=True,
                )
                time.sleep(5.0 * (attempt + 1))
            else:
                raise
        except Exception:
            dst_part.unlink(missing_ok=True)
            raise
    raise RuntimeError(f"Unreachable retry exit for shard_{sid:03d}")


def strip_shards_to_local(
    shard_items: Sequence[Tuple[int, Path]],
    dst_dir: Path,
    kept_pkl_keys: Tuple[str, ...],
    max_disk_fraction: float = 0.65,
    strip_workers: int = 3,
) -> List[Tuple[int, Path]]:
    """
    Download and strip Drive shards in parallel into `dst_dir` keeping only `kept_pkl_keys`.
    Reuses already-verified shards with matching manifest; safely checks disk headroom.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = dst_dir / "cache_manifest.json"
    kept_sorted = sorted(list(kept_pkl_keys))
    if manifest_p.exists():
        try:
            prev = json.loads(manifest_p.read_text(encoding="utf-8"))
            if prev.get("kept_keys") != kept_sorted:
                print("[Cache] Kept key set changed; clearing stale stripped cache...", flush=True)
                for old in dst_dir.glob("shard_*.tar*"):
                    old.unlink(missing_ok=True)
        except Exception:
            pass
    _atomic_write_text(manifest_p, json.dumps({"kept_keys": kept_sorted}, indent=2))

    # Remove stale shards not in current window before checking free space
    target_sids = {sid for sid, _ in shard_items}
    for old in dst_dir.glob("shard_*.tar*"):
        stem = old.name.split(".")[0]
        if stem.startswith("shard_"):
            try:
                old_sid = int(stem.replace("shard_", ""))
                if old_sid not in target_sids:
                    old.unlink(missing_ok=True)
            except ValueError:
                pass

    local_map: Dict[int, Path] = {}
    todo: List[Tuple[int, Path]] = []
    for sid, src_tar in shard_items:
        dst_tar = dst_dir / f"shard_{sid:03d}.tar"
        dst_done = dst_dir / f"shard_{sid:03d}.tar.done"
        if dst_tar.exists() and dst_done.exists() and dst_tar.stat().st_size > 0:
            local_map[sid] = dst_tar
        else:
            todo.append((sid, src_tar))

    if todo:
        t0 = time.time()
        bytes_written = 0
        initial_free = _disk_free_bytes(dst_dir)
        min_free_headroom = min(12 * (1024 ** 3), max(64 * (1024 ** 2), int(0.15 * initial_free)))
        kept_tuple = tuple(kept_pkl_keys)
        completed_new = 0
        total_new = len(todo)

        def _check_disk_guard(next_sid: int) -> None:
            free_now = _disk_free_bytes(dst_dir)
            if bytes_written > max_disk_fraction * initial_free or free_now < min_free_headroom:
                raise RuntimeError(
                    f"Local disk guard triggered at shard {next_sid:03d}: written={bytes_written/1e9:.1f}GB, "
                    f"free={free_now/1e9:.1f}GB < {min_free_headroom/1e9:.1f}GB"
                )

        def _record_done(ret_sid: int, dst_tar_str: str, sz: int) -> None:
            nonlocal bytes_written, completed_new
            local_map[ret_sid] = Path(dst_tar_str)
            bytes_written += sz
            completed_new += 1
            if completed_new % 5 == 0 or completed_new == total_new:
                dt = max(0.1, time.time() - t0)
                print(
                    f"  [CacheStrip] {len(local_map)}/{len(shard_items)} shards cached "
                    f"({bytes_written / (1024 ** 3):.2f} GB @ {bytes_written / (1024 ** 2) / dt:.1f} MB/s | "
                    f"cache free={_disk_free_bytes(dst_dir) / (1024 ** 3):.1f} GB)",
                    flush=True,
                )

        is_raw_copy = set(_KEY_BYTES_EST.keys()).issubset(set(kept_pkl_keys))
        eff_strip_workers = min(int(strip_workers), 2) if is_raw_copy else int(strip_workers)

        if eff_strip_workers <= 1 or len(todo) == 1:
            for sid, src_tar in todo:
                _check_disk_guard(sid)
                ret_sid, dst_tar_str, _, sz = _strip_one_shard_worker(sid, str(src_tar), str(dst_dir), kept_tuple)
                _record_done(ret_sid, dst_tar_str, sz)
        else:
            max_workers = min(eff_strip_workers, len(todo))
            mp_ctx = multiprocessing.get_context("spawn")
            todo_iter = iter(todo)
            in_flight: Dict[concurrent.futures.Future, int] = {}
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as ex:
                for _ in range(max_workers):
                    try:
                        sid, src_tar = next(todo_iter)
                    except StopIteration:
                        break
                    _check_disk_guard(sid)
                    fut = ex.submit(_strip_one_shard_worker, sid, str(src_tar), str(dst_dir), kept_tuple)
                    in_flight[fut] = sid

                while in_flight:
                    done_futs, _ = concurrent.futures.wait(
                        in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_futs:
                        in_flight.pop(fut)
                        ret_sid, dst_tar_str, _, sz = fut.result()
                        _record_done(ret_sid, dst_tar_str, sz)
                        try:
                            next_sid, next_src = next(todo_iter)
                        except StopIteration:
                            next_sid = None
                        if next_sid is not None:
                            _check_disk_guard(next_sid)
                            nfut = ex.submit(
                                _strip_one_shard_worker, next_sid, str(next_src), str(dst_dir), kept_tuple
                            )
                            in_flight[nfut] = next_sid

    return [(sid, local_map[sid]) for sid, _ in shard_items]


def dequantize_and_align_targets(
    targets_cpu: Dict[str, torch.Tensor],
    active_keys: Tuple[str, ...],
    dav2_pool_size: int,
    device: str,
) -> Dict[str, torch.Tensor]:
    """Transfer pinned packed targets to GPU and run vectorized INT8 dequantization (+ DA-V2 24x24 pool if needed)."""
    out: Dict[str, torch.Tensor] = {}
    for k in active_keys:
        spec = FEATURE_SPECS_V2[k]
        if spec["storage"] == "fp16":
            out[k] = targets_cpu[k].to(device, non_blocking=True).float()
        else:
            q_gpu = targets_cpu[f"{k}_q"].to(device, non_blocking=True)
            s_gpu = targets_cpu[f"{k}_s"].to(device, non_blocking=True)
            t = dequantize_int8_per_token(q_gpu, s_gpu)
            if k == "dav2_pat" and dav2_pool_size != t.shape[1]:
                t = (
                    F.adaptive_avg_pool2d(t.permute(0, 3, 1, 2), (dav2_pool_size, dav2_pool_size))
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )
            out[k] = t
    return out


def augment_student_batch_gpu(
    imgs_01: torch.Tensor,
    res_choices: Tuple[int, ...],
    rng: random.Random,
) -> Tuple[torch.Tensor, int]:
    """
    GPU-side student-only augmentation aligned with cached teacher grids:
      - Multi-resolution resize `[256, 320, 384]`
      - Mild RGB brightness & contrast jitter `[0.92, 1.08]`
      - CRITICAL: NO horizontal flip (cached spatial grids & signed DSINE normals must stay aligned!)
    """
    stu_res = rng.choice(res_choices)
    if imgs_01.shape[-2:] != (stu_res, stu_res):
        stu = F.interpolate(imgs_01, size=(stu_res, stu_res), mode="bilinear", align_corners=False)
    else:
        stu = imgs_01

    B = stu.shape[0]
    bright = torch.empty((B, 1, 1, 1), device=stu.device, dtype=torch.float32).uniform_(0.92, 1.08)
    contrast = torch.empty((B, 1, 1, 1), device=stu.device, dtype=torch.float32).uniform_(0.92, 1.08)
    mean_rgb = stu.mean(dim=(-2, -1), keepdim=True)
    stu = (((stu - mean_rgb) * contrast + mean_rgb) * bright).clamp(0.0, 1.0)
    return stu, stu_res


def build_rolling_window_schedule(
    windows: List[List[Tuple[int, Path]]],
    epochs: int,
    window_passes: int = 5,
) -> List[Tuple[int, int, bool]]:
    """
    Build a balanced multi-round window visit schedule `[(win_idx, local_passes, is_anneal), ...]` so:
      - Every window receives exactly `epochs` total local passes without extra 1-pass tail reloads;
      - Consecutive identical windows never occur;
      - The final round sweeps all windows evenly under low-LR cosine annealing.
    """
    m = len(windows)
    if m == 0 or epochs <= 0:
        return []
    if m == 1:
        return [(0, epochs, True)]

    n_rounds = max(1, math.ceil(epochs / max(1, window_passes)))
    base = epochs // n_rounds
    rem = epochs % n_rounds
    # Put larger pass counts in the later round (e.g. epochs=15, window_passes=8 -> [7, 8])
    round_passes = [base + (1 if r >= (n_rounds - rem) else 0) for r in range(n_rounds)]

    schedule: List[Tuple[int, int, bool]] = []
    for r_idx, k in enumerate(round_passes):
        if k <= 0:
            continue
        is_anneal = r_idx == (n_rounds - 1)
        for w in range(m):
            schedule.append((w, k, is_anneal))
    return schedule


@dataclass
class ArmRuntime:
    arm_name: str
    preset_cfg: Dict[str, Any]
    active_keys: Tuple[str, ...]
    dav2_pool_size: int
    total_steps: int
    warmup_steps: int
    local_out_dir: Path
    drive_out_dir: Optional[Path]
    backbone_factory: Optional[Callable[[], nn.Module]] = None
    model_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    opt_state_cpu: Optional[Dict[str, Any]] = None
    sched_state: Optional[Dict[str, Any]] = None
    resume_ckpt_cpu: Optional[Dict[str, Any]] = None
    resume_start_step: int = 0
    global_step: int = 0
    mid_zs_done: bool = False
    history: List[Dict[str, Any]] = field(default_factory=list)
    resident_model: Optional[nn.Module] = None
    resident_compiled: Optional[nn.Module] = None
    resident_opt: Optional[torch.optim.Optimizer] = None
    resident_sched: Optional[torch.optim.lr_scheduler.LambdaLR] = None
    resident_scaler: Optional[torch.amp.GradScaler] = None


def _make_lr_lambda(
    warmup_steps: int,
    total_steps: int,
    resume_start_step: int = 0,
    resume_warmup: int = 100,
) -> Callable[[int], float]:
    def _fn(step: int) -> float:
        if step < warmup_steps:
            base = float(step + 1) / float(max(1, warmup_steps))
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            prog = min(1.0, max(0.0, prog))
            base = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
        if resume_start_step > 0 and step >= resume_start_step:
            base *= min(1.0, float(step - resume_start_step + 1) / float(max(1, resume_warmup)))
        return base
    return _fn


def _create_adamw(param_groups: List[Dict[str, Any]]) -> torch.optim.AdamW:
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.95))


def _move_optimizer_state(opt: torch.optim.Optimizer, device: str | torch.device) -> None:
    for st in opt.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device=device, non_blocking=(str(device) != "cpu"))


def _activate_arm(
    arm: ArmRuntime,
    lr_backbone: float,
    lr_adaptor: float,
    use_compile: bool,
    amp_dtype: torch.dtype,
    device: str,
    keep_resident: bool,
) -> Tuple[nn.Module, nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, torch.amp.GradScaler]:
    if keep_resident and arm.resident_model is not None:
        assert arm.resident_compiled is not None and arm.resident_opt is not None
        assert arm.resident_sched is not None and arm.resident_scaler is not None
        return (
            arm.resident_model,
            arm.resident_compiled,
            arm.resident_opt,
            arm.resident_sched,
            arm.resident_scaler,
        )

    bb = arm.backbone_factory() if arm.backbone_factory is not None else None
    has_weights = (arm.model_state_cpu is not None) or (arm.resume_ckpt_cpu is not None)
    model = RADIOStage1ModelV2(
        preset=arm.arm_name,
        backbone=bb,
        pretrained=(not has_weights and bb is None),
        drop_path_rate=0.05,
    ).to(device)
    if arm.model_state_cpu is not None:
        model.load_state_dict(arm.model_state_cpu, strict=True)
    elif arm.resume_ckpt_cpu is not None:
        raw_stu = getattr(model.student, "_orig_mod", model.student)
        raw_adp = getattr(model.adaptors, "_orig_mod", model.adaptors)
        raw_stu.load_state_dict(_strip_compile_prefix(arm.resume_ckpt_cpu["backbone_state_dict"]), strict=True)
        raw_adp.load_state_dict(_strip_compile_prefix(arm.resume_ckpt_cpu["adaptors_state_dict"]), strict=True)

    opt = _create_adamw([
        {"params": list(model.student.parameters()), "lr": lr_backbone, "weight_decay": 0.05},
        {"params": list(model.adaptors.parameters()), "lr": lr_adaptor, "weight_decay": 0.01},
    ])
    if arm.opt_state_cpu is not None:
        opt.load_state_dict(arm.opt_state_cpu)
        _move_optimizer_state(opt, device)
    for pg, init_lr in zip(opt.param_groups, (lr_backbone, lr_adaptor)):
        pg.setdefault("initial_lr", init_lr)

    lr_fn = _make_lr_lambda(arm.warmup_steps, arm.total_steps, resume_start_step=arm.resume_start_step)
    init_last_ep = arm.global_step if (arm.sched_state is None and arm.global_step > 0) else -1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn, last_epoch=init_last_ep)
    if arm.sched_state is not None:
        sched.load_state_dict(arm.sched_state)
        for pg, init_lr in zip(opt.param_groups, (lr_backbone, lr_adaptor)):
            pg["lr"] = init_lr * lr_fn(arm.global_step)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    compiled: nn.Module = torch.compile(model, mode="default") if use_compile else model

    if keep_resident:
        arm.resident_model = model
        arm.resident_compiled = compiled
        arm.resident_opt = opt
        arm.resident_sched = sched
        arm.resident_scaler = scaler

    return model, compiled, opt, sched, scaler


def _offload_arm(
    arm: ArmRuntime,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LambdaLR,
    keep_resident: bool,
) -> None:
    if keep_resident:
        return
    raw_model = getattr(model, "_orig_mod", model)
    arm.model_state_cpu = _strip_compile_prefix(raw_model.state_dict())
    _move_optimizer_state(opt, "cpu")
    arm.opt_state_cpu = opt.state_dict()
    arm.sched_state = sched.state_dict()
    del model, opt, sched
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _mirror_ckpt_and_history(
    arm: ArmRuntime,
    model: RADIOStage1ModelV2,
    epoch_label: int,
    args_dict: Dict[str, Any],
) -> Path:
    local_ckpt = arm.local_out_dir / "student_last.pt"
    local_hist = arm.local_out_dir / "history.json"
    save_stage1_v2_ckpt(local_ckpt, model, epoch=epoch_label, history=arm.history, args_dict=args_dict)
    _atomic_write_text(local_hist, json.dumps(arm.history, indent=2))

    if arm.drive_out_dir is not None:
        _atomic_copy_file(local_ckpt, arm.drive_out_dir / "student_last.pt")
        _atomic_copy_file(local_hist, arm.drive_out_dir / "history.json")
    return local_ckpt


def _run_zs_eval(
    zs_eval: Any,
    phis_path: Path,
    ckpt_path: Path,
    model: RADIOStage1ModelV2,
    device: str,
) -> Tuple[Any, Dict[str, float]]:
    from run_phase0 import DualZeroShotEvaluator

    raw_model = getattr(model, "_orig_mod", model)
    raw_student = getattr(raw_model.student, "_orig_mod", raw_model.student)
    raw_adaptors = getattr(raw_model.adaptors, "_orig_mod", raw_model.adaptors)

    if zs_eval is None:
        zs_eval = DualZeroShotEvaluator(str(phis_path), str(ckpt_path), device=device)

    zs_eval.anchor.adaptor.load_state_dict(_strip_compile_prefix(raw_adaptors["siglip_sum"].state_dict()), strict=True)
    zs_eval.anchor.adaptor.eval()
    res = zs_eval.eval_backbone(raw_student, batch_size=32)
    return zs_eval, res


@torch.enable_grad()
def _run_end_diagnostics(
    model: RADIOStage1ModelV2,
    diag_shards: Sequence[Tuple[int, Path]],
    arm: ArmRuntime,
    phis_params: Optional[Dict[str, PHISParams]],
    loss_mode: str,
    cos_beta: float,
    batch_size: int,
    decode_workers: int,
    device: str,
    n_diag_batches: int = 4,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Measure end-of-run feature cosines/R^2 AND per-teacher backbone gradient norms/cosines."""
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.eval()

    kept_keys = get_required_pickle_keys([arm.arm_name])
    diag_bs = min(batch_size, 16)
    prefetcher = ShardedTarPrefetcher(
        shard_items=list(diag_shards[:2]),
        active_keys=arm.active_keys,
        kept_pkl_keys=kept_keys,
        batch_size=diag_bs,
        seed=777,
        shuffle_shards=False,
        shuffle_buf_size=64,
        drop_last=False,
        decode_workers=min(4, decode_workers),
    )

    grad_acc: Dict[str, float] = {}
    val_acc: Dict[str, float] = {}
    n_b = 0
    try:
        for imgs_u8, targets_cpu in prefetcher:
            imgs_01 = imgs_u8.to(device, non_blocking=True).float().div_(255.0)
            stu_imgs = F.interpolate(imgs_01, size=(384, 384), mode="bilinear", align_corners=False)
            raw_targets = dequantize_and_align_targets(targets_cpu, arm.active_keys, arm.dav2_pool_size, device)

            raw_model.zero_grad(set_to_none=True)
            preds = raw_model(stu_imgs, target_shapes={k: tuple(v.shape) for k, v in raw_targets.items()})
            _, t_losses, m = compute_stage1_losses_v2(
                preds,
                raw_targets,
                phis_params=phis_params if loss_mode == "phis_dual" else None,
                loss_mode=loss_mode,
                cos_beta=cos_beta,
                compute_metrics=True,
            )
            gd = measure_teacher_backbone_grads_v2(raw_model, t_losses)
            raw_model.zero_grad(set_to_none=True)

            for k, v in gd.items():
                grad_acc[k] = grad_acc.get(k, 0.0) + v
            for k, v in m.items():
                val_acc[k] = val_acc.get(k, 0.0) + v
            n_b += 1
            if n_b >= n_diag_batches:
                break
    finally:
        prefetcher.close()

    grad_avg = {k: round(v / max(1, n_b), 4) for k, v in grad_acc.items()}
    val_avg = {k: round(v / max(1, n_b), 4) for k, v in val_acc.items()}
    return val_avg, grad_avg


def _train_one_pass(
    arm: ArmRuntime,
    pass_label: str,
    shard_items: Sequence[Tuple[int, Path]],
    model: RADIOStage1ModelV2,
    compiled_model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    phis_params: Optional[Dict[str, PHISParams]],
    loss_mode: str,
    cos_beta: float,
    res_choices: Tuple[int, ...],
    batch_size: int,
    amp_dtype: torch.dtype,
    device: str,
    cache_probe_dir: Path,
    decode_workers: int,
    seed: int,
    grad_accum: int = 1,
    strip_dst_dir: Optional[Path] = None,
    strip_min_free_bytes: int = 0,
    zs_eval: Any = None,
    phis_path: Optional[Path] = None,
    args_dict: Optional[Dict[str, Any]] = None,
    eval_zs: bool = True,
    is_final_pass: bool = False,
) -> Tuple[Dict[str, Any], Any, bool]:
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.train()

    rng = random.Random(seed)
    use_mp_loader = strip_dst_dir is None and len(shard_items) >= 2
    nw, pf, total_buf = _choose_loader_workers(len(shard_items)) if use_mp_loader else (0, 1, 0)
    if use_mp_loader and nw >= 1:
        jpeg_threads = max(1, min(3, decode_workers // max(1, nw)))
        ds = _LocalTarBatchDataset(
            shard_items=shard_items,
            active_keys=arm.active_keys,
            batch_size=batch_size,
            seed=seed,
            shuffle_shards=True,
            total_shuffle_buf=total_buf,
            drop_last=True,
            jpeg_threads=jpeg_threads,
        )
        loader: Optional[torch.utils.data.DataLoader] = torch.utils.data.DataLoader(
            ds,
            batch_size=None,
            num_workers=nw,
            prefetch_factor=pf,
            pin_memory=False,
            multiprocessing_context="spawn",
        )
        data_iter = iter(loader)
        prefetcher: Optional[ShardedTarPrefetcher] = None
    else:
        kept_keys = get_required_pickle_keys([arm.arm_name])
        loader = None
        prefetcher = ShardedTarPrefetcher(
            shard_items=shard_items,
            active_keys=arm.active_keys,
            kept_pkl_keys=kept_keys,
            batch_size=batch_size,
            seed=seed,
            shuffle_shards=(strip_dst_dir is None),
            drop_last=True,
            decode_workers=decode_workers,
            strip_dst_dir=strip_dst_dir,
            strip_min_free_bytes=strip_min_free_bytes,
        )
        prefetcher.start()
        data_iter = None

    eff_accum = max(1, int(grad_accum))
    t_pass = time.time()
    running_loss = 0.0
    step_in_pass = 0
    accum_cnt = 0
    accum_loss = 0.0
    step_res = res_choices[0]
    win_data_ms = 0.0
    win_steps = 0
    win_t_start = time.perf_counter()
    strip_aborted = False

    opt.zero_grad(set_to_none=True)
    try:
        while True:
            t0 = time.perf_counter()
            if data_iter is not None:
                try:
                    item = next(data_iter)
                except StopIteration:
                    break
            else:
                item = prefetcher.next_batch()
                if item is None:
                    break
            t1 = time.perf_counter()
            data_ms = (t1 - t0) * 1000.0

            if accum_cnt == 0:
                step_res = rng.choice(res_choices)
            imgs_u8, targets_cpu = item
            imgs_01 = imgs_u8.to(device, non_blocking=True).float().div_(255.0)
            stu_imgs, stu_res = augment_student_batch_gpu(imgs_01, (step_res,), rng)
            raw_targets = dequantize_and_align_targets(targets_cpu, arm.active_keys, arm.dav2_pool_size, device)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                preds = compiled_model(stu_imgs)
                total_loss, _, _ = compute_stage1_losses_v2(
                    preds,
                    raw_targets,
                    phis_params=phis_params if loss_mode == "phis_dual" else None,
                    loss_mode=loss_mode,
                    cos_beta=cos_beta,
                    compute_metrics=False,
                )
            scaled_loss = total_loss / eff_accum

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(total_loss.detach().item())
            accum_cnt += 1
            win_data_ms += data_ms
            if accum_cnt < eff_accum:
                continue

            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                opt.step()

            opt.zero_grad(set_to_none=True)
            sched.step()

            arm.global_step += 1
            step_in_pass += 1
            running_loss += accum_loss / eff_accum
            win_steps += 1
            accum_cnt = 0
            accum_loss = 0.0

            # Mandatory telemetry every 50 steps (sync once per 50 steps instead of per step!)
            if arm.global_step % 50 == 0:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                win_wall_ms = (time.perf_counter() - win_t_start) * 1000.0
                avg_d = win_data_ms / max(1, win_steps)
                avg_g = max(0.0, (win_wall_ms - win_data_ms) / max(1, win_steps))
                io_ratio = avg_d / max(1e-6, avg_d + avg_g)
                imgs_s = (batch_size * eff_accum * win_steps * 1000.0) / max(1e-3, win_wall_ms)
                tmp_free_gb = _disk_free_bytes(cache_probe_dir) / (1024.0 ** 3)
                cur_lr = opt.param_groups[0]["lr"]
                print(
                    f"  [{arm.arm_name} | {pass_label} | step {arm.global_step:04d}/{arm.total_steps:04d}] "
                    f"loss={running_loss / step_in_pass:.4f} res={stu_res} lr={cur_lr:.2e} | "
                    f"data_ms={avg_d:.1f} gpu_ms={avg_g:.1f} io_ratio={io_ratio:.3f} "
                    f"imgs/s={imgs_s:.1f} /tmp_free={tmp_free_gb:.1f}GB",
                    flush=True,
                )
                win_data_ms = 0.0
                win_steps = 0
                win_t_start = time.perf_counter()

        if accum_cnt > 0:
            opt.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if prefetcher is not None:
            strip_aborted = prefetcher.strip_aborted
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if data_iter is not None:
            del data_iter
        if loader is not None:
            del loader

    pass_sec = time.time() - t_pass
    avg_loss = running_loss / max(1, step_in_pass)
    row: Dict[str, Any] = {
        "pass": pass_label,
        "global_step": arm.global_step,
        "train_loss": round(avg_loss, 4),
        "pass_sec": round(pass_sec, 1),
    }

    ckpt_p = _mirror_ckpt_and_history(arm, raw_model, epoch_label=arm.global_step, args_dict=args_dict or {})

    # Midpoint Zero-Shot Check (runs once once >=50% steps completed, if not final pass)
    if eval_zs and phis_path is not None and not arm.mid_zs_done and not is_final_pass:
        if arm.global_step >= max(1, arm.total_steps // 2):
            zs_eval, zs_res = _run_zs_eval(zs_eval, phis_path, ckpt_p, raw_model, device)
            arm.mid_zs_done = True
            row["zero_shot_mid"] = zs_res
            print(f"  [ZS Midpoint | {arm.arm_name}] {zs_res}", flush=True)

    arm.history.append(row)
    _mirror_ckpt_and_history(arm, raw_model, epoch_label=arm.global_step, args_dict=args_dict or {})
    return row, zs_eval, strip_aborted


def _compute_resume_skip_passes(
    history: List[Dict[str, Any]],
    ckpt_step: int,
    windows: Sequence[Sequence[Tuple[int, Path]]],
    schedule: Sequence[Tuple[int, int, bool]],
    avg_samples_per_shard: int,
    eff_bs: int,
    eff_accum: int,
    epochs: int,
    window_passes: int,
) -> Tuple[int, int, Optional[int]]:
    """Compute `(ckpt_num_windows, skip_passes, new_total_steps)` when resuming a rolling-window run."""
    win_indices: List[int] = []
    for r in history:
        m = re.match(r"win(\d+)", str(r.get("pass", "")))
        if m:
            win_indices.append(int(m.group(1)))
    ckpt_num_windows = (max(win_indices) + 1) if win_indices else 0
    hist_r1_passes = sum(1 for r in history if "*" not in str(r.get("pass", "")))
    r1_per_win = max(1, epochs - window_passes)

    if ckpt_num_windows == len(windows):
        last_step = int(history[-1].get("global_step", 0)) if history else 0
        extra = 1 if (history and ckpt_step > last_step) else 0
        return ckpt_num_windows, len(history) + extra, None
    if ckpt_num_windows > 0 and hist_r1_passes >= ckpt_num_windows * r1_per_win:
        skip_passes = sum(k for _, k, is_anneal in schedule if not is_anneal)
        rem_steps = sum(
            max(1, _estimate_pass_steps(len(windows[w_idx]), avg_samples_per_shard, eff_bs) // eff_accum) * k
            for w_idx, k, is_anneal in schedule
            if is_anneal
        )
        return ckpt_num_windows, skip_passes, ckpt_step + rem_steps
    return ckpt_num_windows, 0, None


def run_stage1_training(
    arms: List[str],
    epochs: int = 15,
    batch_size: int = 0,
    grad_accum: int = 1,
    lr_backbone: float = 2e-4,
    lr_adaptor: float = 8e-4,
    loss_mode: str = "phis_dual",
    cos_beta: float = 0.7,
    multi_res: bool = True,
    cache_mode: str = "auto",
    window_passes: int = 5,
    drive_dir: str = "/content/drive/MyDrive/multi_teacher_distill/cache_v2",
    phis_stats: str = "",
    local_cache_dir: str = "",
    win_cache_dir: str = "",
    out_dir: str = "/content/outputs_phase2",
    drive_ckpt_dir: str = "/content/drive/MyDrive/multi_teacher_distill/phase2_ckpts",
    start_shard: int = 0,
    end_shard: int = 0,
    decode_workers: int = 6,
    use_compile: bool = True,
    eval_zs: bool = True,
    seed: int = 42,
    backbone_factories: Optional[Dict[str, Callable[[], nn.Module]]] = None,
    zs_eval_holder: Optional[Dict[str, Any]] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Execute Stage-1 training for one or more arms sharing the 60-shard Drive cache.
    Returns summary dict keyed by arm name with `ckpt_path`, `history`, `zero_shot`, `grads`.
    """
    t_all = time.time()
    seed_everything(seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        cc_major, _ = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        eff_bs = batch_size if batch_size > 0 else (128 if vram_gb >= 25.0 else 64)
        gpu_name = torch.cuda.get_device_name(0)
    else:
        vram_gb = 0.0
        amp_dtype = torch.float32
        eff_bs = batch_size if batch_size > 0 else 16
        gpu_name = "cpu"
    eff_accum = max(1, int(grad_accum))
    eff_global_bs = eff_bs * eff_accum
    bs_label = f"{eff_bs}x{eff_accum}={eff_global_bs}" if eff_accum > 1 else str(eff_bs)

    for arm in arms:
        if arm not in TEACHER_PRESETS:
            raise ValueError(f"Unknown arm '{arm}'. Available: {list(TEACHER_PRESETS.keys())}")

    drive_root = Path(drive_dir).expanduser()
    phis_path = resolve_phis_stats_path(phis_stats, drive_root)
    phis_raw = torch.load(phis_path, map_location="cpu", weights_only=False)
    phis_params = {k: PHISParams.from_state_dict(v).to(device) for k, v in phis_raw["params"].items()}

    shard_records = discover_shards(drive_root, start_shard=start_shard, end_shard=end_shard)
    shard_items = [(sid, p) for sid, p, _ in shard_records]
    avg_samples_per_shard = max(1, sum(n for _, _, n in shard_records) // len(shard_records))

    kept_union = get_required_pickle_keys(arms)
    est_shard_bytes = estimate_stripped_shard_bytes(kept_union, samples_per_shard=avg_samples_per_shard)
    est_total_bytes = est_shard_bytes * len(shard_items)

    tmp_base = Path(os.environ.get("TMPDIR", "/tmp"))
    local_dir = Path(local_cache_dir).expanduser() if local_cache_dir else (tmp_base / "stage1_local_cache")
    win_dir = Path(win_cache_dir).expanduser() if win_cache_dir else (tmp_base / "stage1_win")
    probe_dir = win_dir if cache_mode == "rolling_window" else local_dir
    probe_dir.mkdir(parents=True, exist_ok=True)
    free_tmp = _disk_free_bytes(probe_dir)

    # Check if stripped_local already has a complete valid cache for `kept_union`
    local_complete = False
    manifest_p = local_dir / "cache_manifest.json"
    if manifest_p.exists():
        try:
            prev_keys = json.loads(manifest_p.read_text(encoding="utf-8")).get("kept_keys", [])
            if set(kept_union).issubset(set(prev_keys)):
                local_complete = all(
                    (local_dir / f"shard_{sid:03d}.tar").exists()
                    and (local_dir / f"shard_{sid:03d}.tar.done").exists()
                    for sid, _ in shard_items
                )
        except Exception:
            local_complete = False

    chosen_mode = cache_mode
    if chosen_mode == "auto":
        chosen_mode = "stripped_local" if (local_complete or est_total_bytes <= 0.72 * free_tmp) else "rolling_window"
    elif chosen_mode == "stripped_local" and not local_complete and est_total_bytes > 0.72 * free_tmp:
        print(
            f"[Cache] Stripped size est {est_total_bytes / (1024 ** 3):.1f} GB > 72% of free scratch disk "
            f"({free_tmp / (1024 ** 3):.1f} GB at {probe_dir}); auto-falling back to rolling_window!",
            flush=True,
        )
        chosen_mode = "rolling_window"

    active_cache_dir = win_dir if chosen_mode == "rolling_window" else local_dir
    active_cache_dir.mkdir(parents=True, exist_ok=True)
    free_tmp = _disk_free_bytes(active_cache_dir)

    res_choices = (256, 320, 384) if multi_res else (384,)
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    drive_ckpt_root = resolve_optional_mirror_dir(drive_ckpt_dir, out_root)

    print(
        f"=== Phase 2 Stage 1 | GPU={gpu_name} ({vram_gb:.1f}GB) | dtype={amp_dtype} | B={bs_label} | "
        f"mode={chosen_mode} | arms={arms} | shards={len(shard_items)} | epochs={epochs} ===",
        flush=True,
    )
    print(
        f"[Cache] Union kept keys ({len(kept_union)}): {kept_union} | "
        f"est_total={est_total_bytes / (1024 ** 3):.1f}GB | scratch free={free_tmp / (1024 ** 3):.1f}GB ({active_cache_dir})",
        flush=True,
    )

    # Compute exact window schedule & total_steps upfront for Cosine LR
    if chosen_mode == "rolling_window":
        max_win_shards, ram_capped = _max_rolling_window_shards(free_tmp, est_shard_bytes)
        if max_win_shards >= len(shard_items):
            windows = [shard_items]
        else:
            n_win = math.ceil(len(shard_items) / max_win_shards)
            win_sz = math.ceil(len(shard_items) / n_win)
            windows = [shard_items[i : i + win_sz] for i in range(0, len(shard_items), win_sz)]
        schedule = build_rolling_window_schedule(windows, epochs=epochs, window_passes=window_passes)
        steps_per_full_epoch = sum(
            max(1, _estimate_pass_steps(len(w), avg_samples_per_shard, eff_bs) // eff_accum) for w in windows
        )
        total_steps = sum(
            max(1, _estimate_pass_steps(len(windows[w_idx]), avg_samples_per_shard, eff_bs) // eff_accum) * k
            for w_idx, k, _ in schedule
        )
        budget_label = "55% free / 60% RAM" if ram_capped else "55% free"
        print(
            f"[RollingWindow] {len(windows)} windows (sizes={[len(w) for w in windows]}, "
            f"~{len(windows[0]) * est_shard_bytes / (1024 ** 3):.1f} GB/win <= {budget_label}) | schedule={schedule}",
            flush=True,
        )
    else:
        windows = [shard_items]
        schedule = []
        steps_per_full_epoch = max(1, _estimate_pass_steps(len(shard_items), avg_samples_per_shard, eff_bs) // eff_accum)
        total_steps = max(1, epochs * steps_per_full_epoch)

    warmup_steps = max(1, int(round(0.5 * steps_per_full_epoch)))
    args_dict = {
        "arms": arms,
        "epochs": epochs,
        "batch_size": eff_bs,
        "grad_accum": eff_accum,
        "effective_batch_size": eff_global_bs,
        "lr_backbone": lr_backbone,
        "lr_adaptor": lr_adaptor,
        "loss_mode": loss_mode,
        "cos_beta": cos_beta,
        "multi_res": multi_res,
        "cache_mode": chosen_mode,
        "seed": seed,
    }

    runtimes: Dict[str, ArmRuntime] = {}
    for arm_name in arms:
        cfg = get_preset_config(arm_name)
        l_out = out_root / arm_name
        l_out.mkdir(parents=True, exist_ok=True)
        d_out = (drive_ckpt_root / arm_name) if drive_ckpt_root is not None else None
        runtimes[arm_name] = ArmRuntime(
            arm_name=arm_name,
            preset_cfg=cfg,
            active_keys=cfg["active_keys"],
            dav2_pool_size=int(cfg["dav2_pool_size"]),
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            local_out_dir=l_out,
            drive_out_dir=d_out,
            backbone_factory=(backbone_factories or {}).get(arm_name),
        )

    skip_passes_by_arm: Dict[str, int] = {a: 0 for a in arms}
    if resume and chosen_mode == "rolling_window" and len(arms) == 1:
        arm_name = arms[0]
        arm = runtimes[arm_name]
        cands = [arm.local_out_dir / "student_last.pt"]
        if arm.drive_out_dir is not None:
            cands.append(arm.drive_out_dir / "student_last.pt")
        ckpt_p = next((p for p in cands if p.exists() and p.stat().st_size > 0), None)
        if ckpt_p is not None:
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            if ck.get("preset") == arm_name:
                arm.resume_ckpt_cpu = ck
                arm.history = list(ck.get("history", []))
                ckpt_step = int(ck.get("epoch", 0))
                arm.global_step = ckpt_step
                arm.resume_start_step = ckpt_step
                arm.mid_zs_done = any("zero_shot_mid" in r for r in arm.history)
                ckpt_wins, sp_cnt, new_total = _compute_resume_skip_passes(
                    history=arm.history,
                    ckpt_step=ckpt_step,
                    windows=windows,
                    schedule=schedule,
                    avg_samples_per_shard=avg_samples_per_shard,
                    eff_bs=eff_bs,
                    eff_accum=eff_accum,
                    epochs=epochs,
                    window_passes=window_passes,
                )
                if new_total is not None:
                    arm.total_steps = new_total
                skip_passes_by_arm[arm_name] = sp_cnt
                print(
                    f"[Resume] Loaded {arm_name} from {ckpt_p}: step={arm.global_step}/{arm.total_steps}, "
                    f"hist_passes={len(arm.history)}, ckpt_wins={ckpt_wins} vs cur_wins={len(windows)}, "
                    f"skip_passes={sp_cnt}",
                    flush=True,
                )
    elif resume:
        print(
            f"[Resume] Warning: --resume ignored (mode={chosen_mode}, len(arms)={len(arms)}).",
            flush=True,
        )

    keep_resident = len(arms) == 1
    zs_eval = zs_eval_holder.get("eval") if zs_eval_holder is not None else None
    last_local_shards: List[Tuple[int, Path]] = []

    if chosen_mode == "stripped_local":
        if not local_complete:
            _atomic_write_text(manifest_p, json.dumps({"kept_keys": sorted(list(kept_union))}, indent=2))
            for old in local_dir.glob("shard_*.tar*"):
                old.unlink(missing_ok=True)

        # In stripped_local, run epochs 1..E per arm; arm 0 epoch 1 streams Drive -> /tmp/stage1_local_cache
        for a_idx, arm_name in enumerate(arms):
            arm = runtimes[arm_name]
            model, compiled, opt, sched, scaler = _activate_arm(
                arm, lr_backbone, lr_adaptor, use_compile, amp_dtype, device, keep_resident
            )
            for ep in range(1, epochs + 1):
                use_drive_stream = (a_idx == 0 and ep == 1 and not local_complete)
                if use_drive_stream:
                    cur_shards = shard_items
                    strip_dir = local_dir
                    min_free = min(12 * (1024 ** 3), max(64 * (1024 ** 2), int(0.15 * free_tmp)))
                else:
                    cur_shards = [
                        (sid, local_dir / f"shard_{sid:03d}.tar")
                        if (local_dir / f"shard_{sid:03d}.tar").exists()
                        and (local_dir / f"shard_{sid:03d}.tar.done").exists()
                        else (sid, p)
                        for sid, p in shard_items
                    ]
                    strip_dir = None
                    min_free = 0

                _, zs_eval, aborted = _train_one_pass(
                    arm=arm,
                    pass_label=f"ep{ep:02d}/{epochs:02d}",
                    shard_items=cur_shards,
                    model=model,
                    compiled_model=compiled,
                    opt=opt,
                    sched=sched,
                    scaler=scaler,
                    phis_params=phis_params,
                    loss_mode=loss_mode,
                    cos_beta=cos_beta,
                    res_choices=res_choices,
                    batch_size=eff_bs,
                    amp_dtype=amp_dtype,
                    device=device,
                    cache_probe_dir=local_dir,
                    decode_workers=decode_workers,
                    seed=seed + ep * 101 + a_idx * 17,
                    grad_accum=eff_accum,
                    strip_dst_dir=strip_dir,
                    strip_min_free_bytes=min_free,
                    zs_eval=zs_eval,
                    phis_path=phis_path,
                    args_dict=args_dict,
                    eval_zs=eval_zs,
                    is_final_pass=(ep == epochs),
                )
                if use_drive_stream and not aborted:
                    local_complete = True
                last_local_shards = [
                    (sid, local_dir / f"shard_{sid:03d}.tar")
                    if (local_dir / f"shard_{sid:03d}.tar").exists()
                    and (local_dir / f"shard_{sid:03d}.tar.done").exists()
                    else (sid, p)
                    for sid, p in shard_items
                ]

            # Final ZS + grad diagnostics for this arm before unloading
            raw_model = getattr(model, "_orig_mod", model)
            val_avg, grad_avg = _run_end_diagnostics(
                raw_model, last_local_shards, arm, phis_params, loss_mode, cos_beta, eff_bs, decode_workers, device
            )
            ckpt_p = _mirror_ckpt_and_history(arm, raw_model, epoch_label=epochs, args_dict=args_dict)
            zs_final = {}
            if eval_zs:
                zs_eval, zs_final = _run_zs_eval(zs_eval, phis_path, ckpt_p, raw_model, device)
            arm.history[-1]["val"] = val_avg
            arm.history[-1]["grads"] = grad_avg
            if zs_final:
                arm.history[-1]["zero_shot"] = zs_final
            _mirror_ckpt_and_history(arm, raw_model, epoch_label=epochs, args_dict=args_dict)
            print(
                f"=== Finished {arm_name} | grad_ratio={grad_avg.get('grad_max_min_ratio', 0):.2f}x | "
                f"ZS={zs_final} ===",
                flush=True,
            )
            _offload_arm(arm, model, opt, sched, keep_resident)

    else:
        # Rolling window mode: download each window once, train ALL arms on it for K local passes!
        win_dir.mkdir(parents=True, exist_ok=True)
        loaded_win_idx: Optional[int] = None
        local_win_shards: List[Tuple[int, Path]] = []
        skip_passes = skip_passes_by_arm[arms[0]] if len(arms) == 1 else 0
        pass_cursor = 0

        for visit_idx, (w_idx, k_passes, is_anneal) in enumerate(schedule):
            if skip_passes > 0 and pass_cursor + k_passes <= skip_passes:
                pass_cursor += k_passes
                print(
                    f"[Resume] Skipping completed visit {visit_idx + 1}/{len(schedule)} "
                    f"(window {w_idx + 1}/{len(windows)}, {k_passes} passes, 0 Drive download).",
                    flush=True,
                )
                continue
            if loaded_win_idx != w_idx:
                print(
                    f"\n[RollingWindow] Loading window {w_idx + 1}/{len(windows)} "
                    f"({len(windows[w_idx])} shards) -> {win_dir}...",
                    flush=True,
                )
                local_win_shards = strip_shards_to_local(
                    windows[w_idx], win_dir, kept_pkl_keys=kept_union, max_disk_fraction=0.65
                )
                loaded_win_idx = w_idx
            else:
                print(
                    f"\n[RollingWindow] Reusing already-cached window {w_idx + 1}/{len(windows)} "
                    f"(0 Drive download!) for {k_passes} passes (anneal={is_anneal})",
                    flush=True,
                )

            is_last_visit = visit_idx == len(schedule) - 1
            for a_idx, arm_name in enumerate(arms):
                arm = runtimes[arm_name]
                model, compiled, opt, sched, scaler = _activate_arm(
                    arm, lr_backbone, lr_adaptor, use_compile, amp_dtype, device, keep_resident
                )
                for kp in range(1, k_passes + 1):
                    if skip_passes > 0 and pass_cursor < skip_passes:
                        pass_cursor += 1
                        continue
                    if skip_passes > 0:
                        pass_cursor += 1
                    label = f"win{w_idx}{'*' if is_anneal else ''}_{kp}/{k_passes}"
                    _, zs_eval, _ = _train_one_pass(
                        arm=arm,
                        pass_label=label,
                        shard_items=local_win_shards,
                        model=model,
                        compiled_model=compiled,
                        opt=opt,
                        sched=sched,
                        scaler=scaler,
                        phis_params=phis_params,
                        loss_mode=loss_mode,
                        cos_beta=cos_beta,
                        res_choices=res_choices,
                        batch_size=eff_bs,
                        amp_dtype=amp_dtype,
                        device=device,
                        cache_probe_dir=win_dir,
                        decode_workers=decode_workers,
                        seed=seed + visit_idx * 1009 + kp * 37 + a_idx * 13,
                        grad_accum=eff_accum,
                        strip_dst_dir=None,
                        zs_eval=zs_eval,
                        phis_path=phis_path,
                        args_dict=args_dict,
                        eval_zs=eval_zs,
                        is_final_pass=(is_last_visit and kp == k_passes),
                    )

                if is_last_visit:
                    raw_model = getattr(model, "_orig_mod", model)
                    val_avg, grad_avg = _run_end_diagnostics(
                        raw_model, local_win_shards, arm, phis_params, loss_mode, cos_beta, eff_bs, decode_workers, device
                    )
                    ckpt_p = _mirror_ckpt_and_history(arm, raw_model, epoch_label=epochs, args_dict=args_dict)
                    zs_final = {}
                    if eval_zs:
                        zs_eval, zs_final = _run_zs_eval(zs_eval, phis_path, ckpt_p, raw_model, device)
                    arm.history[-1]["val"] = val_avg
                    arm.history[-1]["grads"] = grad_avg
                    if zs_final:
                        arm.history[-1]["zero_shot"] = zs_final
                    _mirror_ckpt_and_history(arm, raw_model, epoch_label=epochs, args_dict=args_dict)
                    print(
                        f"=== Finished {arm_name} | grad_ratio={grad_avg.get('grad_max_min_ratio', 0):.2f}x | "
                        f"ZS={zs_final} ===",
                        flush=True,
                    )

                _offload_arm(arm, model, opt, sched, keep_resident)

    if zs_eval_holder is not None and zs_eval is not None:
        zs_eval_holder["eval"] = zs_eval

    # Free any resident single-arm GPU refs cleanly
    for arm in runtimes.values():
        arm.resident_model = None
        arm.resident_compiled = None
        arm.resident_opt = None
        arm.resident_sched = None
        arm.resident_scaler = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary: Dict[str, Any] = {
        "total_sec": round(time.time() - t_all, 1),
        "cache_mode": chosen_mode,
        "batch_size": eff_bs,
        "grad_accum": eff_accum,
        "effective_batch_size": eff_global_bs,
        "epochs": epochs,
        "arms": {},
    }
    for arm_name, arm in runtimes.items():
        last_row = arm.history[-1] if arm.history else {}
        summary["arms"][arm_name] = {
            "ckpt_path": str(arm.local_out_dir / "student_last.pt"),
            "drive_ckpt_path": str(arm.drive_out_dir / "student_last.pt") if arm.drive_out_dir is not None else None,
            "final_val": last_row.get("val", {}),
            "final_grads": last_row.get("grads", {}),
            "zero_shot": last_row.get("zero_shot", {}),
            "history": arm.history,
        }
    return summary


def run_io_self_test() -> None:
    """Fast ~3s pre-flight synthetic test verifying CacheStrip, schedule, and spawn DataLoader."""
    root = Path("/tmp/stage1_io_selftest")
    shutil.rmtree(root, ignore_errors=True)
    try:
        raw_dir = root / "raw_shards"
        dst_dir = root / "stripped"
        raw_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(123)
        jpg_buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(jpg_buf, format="JPEG")
        jpg_bytes = jpg_buf.getvalue()

        shard_items: List[Tuple[int, Path]] = []
        for sid in range(6):
            tp = raw_dir / f"shard_{sid:03d}.tar"
            with tarfile.open(tp, "w") as tf:
                for i in range(8):
                    rec = {
                        "jpg": jpg_bytes,
                        "meta": {"id": f"{sid}_{i}"},
                        "siglip_sum": rng.standard_normal(16).astype(np.float16),
                        "dino_cls": rng.standard_normal(16).astype(np.float16),
                        "siglip_pat_q": rng.integers(-127, 127, (6, 6, 16), dtype=np.int8),
                        "siglip_pat_s": rng.random((6, 6)).astype(np.float16),
                        "dino_pat_q": rng.integers(-127, 127, (8, 8, 16), dtype=np.int8),
                        "dino_pat_s": rng.random((8, 8)).astype(np.float16),
                        "dino_mid_q": rng.integers(-127, 127, (8, 8, 16), dtype=np.int8),
                        "dino_mid_s": rng.random((8, 8)).astype(np.float16),
                        "dav2_pat_q": rng.integers(-127, 127, (8, 8, 16), dtype=np.int8),
                        "dav2_pat_s": rng.random((8, 8)).astype(np.float16),
                    }
                    blob = pickle.dumps(rec, protocol=5)
                    ti = tarfile.TarInfo(name=f"s_{sid}_{i}.pkl")
                    ti.size = len(blob)
                    tf.addfile(ti, io.BytesIO(blob))
            shard_items.append((sid, tp))

        sched2 = build_rolling_window_schedule([shard_items[:3], shard_items[3:]], epochs=15, window_passes=8)
        assert sched2 == [(0, 7, False), (1, 7, False), (0, 8, True), (1, 8, True)], f"Bad sched2: {sched2}"
        sched3 = build_rolling_window_schedule(
            [shard_items[:2], shard_items[2:4], shard_items[4:]], epochs=15, window_passes=8
        )
        assert len(sched3) == 6 and all(
            sum(k for w, k, _ in sched3 if w == wi) == 15 for wi in range(3)
        ), f"Bad sched3: {sched3}"

        kept_union = get_required_pickle_keys(["v1_1_3t_24", "v1_2a_3t_hr_mid"])
        local1 = strip_shards_to_local(shard_items, dst_dir, kept_pkl_keys=kept_union, strip_workers=3)
        assert len(local1) == 6
        for sid, p in local1:
            assert p.exists() and (dst_dir / f"shard_{sid:03d}.tar.done").exists()

        t_reuse = time.time()
        local2 = strip_shards_to_local(shard_items, dst_dir, kept_pkl_keys=kept_union, strip_workers=3)
        assert (time.time() - t_reuse) < 0.2 and len(local2) == 6

        cfg = get_preset_config("v1_1_3t_24")
        ds = _LocalTarBatchDataset(
            shard_items=local1,
            active_keys=cfg["active_keys"],
            batch_size=4,
            seed=42,
            shuffle_shards=True,
            total_shuffle_buf=16,
            drop_last=True,
            jpeg_threads=2,
        )
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=None,
            num_workers=2,
            prefetch_factor=1,
            pin_memory=False,
            multiprocessing_context="spawn",
        )
        batches = list(loader)
        assert len(batches) == 12, f"Expected 12 batches, got {len(batches)}"
        imgs_u8, targets = batches[0]
        assert imgs_u8.shape == (4, 3, 64, 64) and imgs_u8.dtype == torch.uint8
        assert imgs_u8.is_contiguous() and not imgs_u8.is_pinned()
        assert "dino_mid_q" not in targets and "dino_mid_s" not in targets
        assert targets["siglip_sum"].shape == (4, 16) and targets["siglip_sum"].dtype == torch.float16
        assert targets["siglip_pat_q"].shape == (4, 6, 6, 16) and targets["siglip_pat_q"].dtype == torch.int8
        assert targets["dav2_pat_q"].shape == (4, 8, 8, 16) and targets["dav2_pat_q"].dtype == torch.int8
        del loader, batches
        print("STAGE1_IO_SELF_TEST_PASSED", flush=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Anti-IO-Trap Stage-1 Multi-Teacher Trainer")
    parser.add_argument("--self-test-io", action="store_true", help="Run fast synthetic I/O self-test and exit")
    parser.add_argument(
        "--arms",
        type=str,
        default="v1_2d_5t_all",
        help="Comma-separated presets from TEACHER_PRESETS",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=0, help="0=auto (128 if VRAM>=25GB else 64)")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--lr-backbone", type=float, default=2e-4)
    parser.add_argument("--lr-adaptor", type=float, default=8e-4)
    parser.add_argument("--loss-mode", type=str, choices=["phis_dual", "raw_mse"], default="phis_dual")
    parser.add_argument("--cos-beta", type=float, default=0.7)
    parser.add_argument("--multi-res", action="store_true", default=True)
    parser.add_argument("--no-multi-res", action="store_false", dest="multi_res")
    parser.add_argument("--cache-mode", type=str, choices=["stripped_local", "rolling_window", "auto"], default="auto")
    parser.add_argument("--window-passes", type=int, default=5)
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/multi_teacher_distill/cache_v2")
    parser.add_argument("--phis-stats", type=str, default="")
    parser.add_argument("--local-cache-dir", type=str, default="", help="Default: $TMPDIR/stage1_local_cache")
    parser.add_argument("--win-cache-dir", type=str, default="", help="Default: $TMPDIR/stage1_win")
    parser.add_argument("--out-dir", type=str, default="/content/outputs_phase2")
    parser.add_argument("--drive-ckpt-dir", type=str, default="/content/drive/MyDrive/multi_teacher_distill/phase2_ckpts")
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=0, help="0 = auto-discover all shard_XXX.tar >= start-shard")
    parser.add_argument("--decode-workers", type=int, default=6)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume single-arm rolling_window run from student_last.pt")
    parser.add_argument("--eval-zs", action="store_true", default=True)
    parser.add_argument("--no-eval-zs", action="store_false", dest="eval_zs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test_io:
        run_io_self_test()
        return

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary = run_stage1_training(
        arms=arms,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_backbone=args.lr_backbone,
        lr_adaptor=args.lr_adaptor,
        loss_mode=args.loss_mode,
        cos_beta=args.cos_beta,
        multi_res=args.multi_res,
        cache_mode=args.cache_mode,
        window_passes=args.window_passes,
        drive_dir=args.drive_dir,
        phis_stats=args.phis_stats,
        local_cache_dir=args.local_cache_dir,
        win_cache_dir=args.win_cache_dir,
        out_dir=args.out_dir,
        drive_ckpt_dir=args.drive_ckpt_dir,
        start_shard=args.start_shard,
        end_shard=args.end_shard,
        decode_workers=args.decode_workers,
        use_compile=not args.no_compile,
        eval_zs=args.eval_zs,
        seed=args.seed,
        resume=args.resume,
    )
    out_p = Path(args.out_dir).expanduser() / "stage1_v2_summary.json"
    _atomic_write_text(out_p, json.dumps(summary, indent=2))
    print(f"=== Saved Stage 1 v2 summary -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
