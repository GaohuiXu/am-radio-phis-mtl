"""
Phase 1a Pre-Probe (3-5 min, <0.3 CU):
Verifies ALL prerequisites before launching the 60,000-sample Phase 1b offline cache build:
  1. Google Drive 5TB mount (/content/drive/MyDrive/multi_teacher_distill/cache_v2):
       - Verifies mount, free TB space, and real .tar write/read throughput (MB/s).
  2. All 5 Heterogeneous Giant Teachers on GPU:
       - T1: google/siglip-so400m-patch14-384      (ViT-SO400M) -> sum [1152], pat [27x27x1152]
       - T2: facebook/dinov2-large @ 518px         (ViT-Large)  -> cls [1024], pat/mid [37x37x1024]
       - T3: depth-anything/Depth-Anything-V2-Large @ 518px     -> pat [48x48x256]
       - T4: facebook/sam2.1-hiera-large           (Hiera+FPN)  -> inspect embeddings & speed @ 1024 vs 512 -> pat [48x48x256]
       - T5: baegwangbin/DSINE (EfficientNet-B5 CNN, 3D Normal) -> inspect penultimate feature dim & hook -> pat [48x48xC] + nrm [48x48x3]
  3. Exact PHI-S Verification across ALL 5 teachers (cosine err < 1e-5, inverse err, variance disparity).
  4. Per-Token Symmetric INT8 Quantization Fidelity (raw cosine > 0.999, exact bytes/sample & 60k total GB).
  5. Dataset Metadata Inspection (1aurent/ADE20K scene, detection-datasets/coco objects, tanganke/sun397 label names)
     so Phase 1b's 70%-indoor / 30%-general filter is 100% verified against real schema!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phis import RunningFeatureStats, fit_phis_from_stats, verify_phis_exactness


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


def _norm(x: torch.Tensor, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> torch.Tensor:
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


def quantize_int8_per_token(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token INT8 quantization along last channel dim."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(xf / scale).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_int8_per_token(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.float()


def probe_google_drive() -> Dict:
    res: Dict = {"mounted": False}
    drive_root = Path("/content/drive/MyDrive")
    if not drive_root.exists():
        res["note"] = "/content/drive/MyDrive not found (drivemount did not mount)"
        return res

    res["mounted"] = True
    usage = shutil.disk_usage(drive_root)
    res["total_tb"] = round(usage.total / (1024 ** 4), 3)
    res["free_tb"] = round(usage.free / (1024 ** 4), 3)

    test_dir = drive_root / "multi_teacher_distill" / "cache_v2"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_file = test_dir / "_phase1a_io_probe.bin"
    payload = os.urandom(32 * 1024 * 1024)  # 32 MB

    t0 = time.perf_counter()
    with open(test_file, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    dt_w = time.perf_counter() - t0

    t1 = time.perf_counter()
    with open(test_file, "rb") as f:
        read_back = f.read()
    dt_r = time.perf_counter() - t1

    assert len(read_back) == len(payload)
    test_file.unlink(missing_ok=True)
    res["write_32mb_sec"] = round(dt_w, 3)
    res["write_mb_per_sec"] = round(32.0 / max(1e-4, dt_w), 1)
    res["read_32mb_sec"] = round(dt_r, 3)
    res["read_mb_per_sec"] = round(32.0 / max(1e-4, dt_r), 1)
    res["target_dir"] = str(test_dir)
    return res


def probe_datasets_schema() -> Dict:
    from datasets import load_dataset

    out: Dict = {}

    # 1. ADE20K scene labels
    try:
        ds = load_dataset("1aurent/ADE20K", split="train", streaming=True)
        scenes = []
        folders = []
        for i, row in enumerate(ds):
            if i >= 200:
                break
            scenes.append(str(row.get("scene", "")))
            folders.append(str(row.get("folder", "")))
        out["ADE20K"] = {
            "sample_scenes": sorted(list(set(scenes)))[:25],
            "sample_folders": sorted(list(set(folders)))[:15],
        }
    except Exception as e:
        out["ADE20K"] = {"error": str(e)}

    # 2. COCO objects schema
    try:
        ds = load_dataset("detection-datasets/coco", split="train", streaming=True)
        cat_names = None
        if hasattr(ds, "features") and ds.features and "objects" in ds.features:
            obj_f = ds.features["objects"]
            try:
                cat_names = obj_f["category"].feature.names
            except Exception:
                cat_names = str(obj_f)[:200]
        first_objs = None
        for row in ds:
            first_objs = {k: str(v)[:80] for k, v in row["objects"].items()}
            break
        out["COCO"] = {
            "category_names_head": cat_names[:20] if isinstance(cat_names, list) else cat_names,
            "n_categories": len(cat_names) if isinstance(cat_names, list) else -1,
            "sample_objects": first_objs,
        }
    except Exception as e:
        out["COCO"] = {"error": str(e)}

    # 3. SUN397 label names
    try:
        ds = load_dataset("tanganke/sun397", split="train", streaming=True)
        names = ds.features["label"].names if (ds.features and "label" in ds.features) else []
        indoor_kw = (
            "bedroom", "living", "kitchen", "bathroom", "dining", "office", "hallway",
            "corridor", "closet", "stair", "attic", "basement", "den", "nursery",
            "playroom", "pantry", "laundry", "utility", "lobby", "classroom", "library",
            "bookstore", "shop", "store", "cafe", "restaurant", "hotel", "dorm",
            "apartment", "studio", "garage", "porch", "balcony", "indoor", "room",
        )
        indoor_matched = [n for n in names if any(k in n.lower() for k in indoor_kw)]
        out["SUN397"] = {
            "total_classes": len(names),
            "indoor_matched_count": len(indoor_matched),
            "sample_indoor_classes": indoor_matched[:25],
        }
    except Exception as e:
        out["SUN397"] = {"error": str(e)}

    return out


def load_dsine_teacher(device: str) -> Tuple[Optional[nn.Module], Dict]:
    info: Dict = {}
    try:
        try:
            from teachers_v2 import _load_dsine_robust
        except ImportError:
            from v1_code.teachers_v2 import _load_dsine_robust

        t0 = time.time()
        print("[DSINE] Loading via robust sparse/offline-safe loader (hugoycj/DSINE-hub:main)...", flush=True)
        pred, model = _load_dsine_robust(torch.device(device))
        info["repo"] = "hugoycj/DSINE-hub:main"
        info["load_sec"] = round(time.time() - t0, 2)
        info["wrapper_type"] = type(pred).__name__
        info["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        info["top_children"] = [n for n, _ in model.named_children()]
        if hasattr(model, "decoder"):
            info["decoder_children"] = [(n, type(m).__name__) for n, m in model.decoder.named_children()]
        return pred, info
    except Exception as e:
        info["err_robust"] = str(e)
        print(f"[DSINE] Robust loader failed: {e}", flush=True)

    for repo in ("hugoycj/DSINE-hub:main", "baegwangbin/DSINE:main"):
        try:
            t0 = time.time()
            print(f"[DSINE] Trying torch.hub.load('{repo}', 'DSINE')...", flush=True)
            pred = torch.hub.load(repo, "DSINE", trust_repo=True)
            info["repo"] = repo
            info["load_sec"] = round(time.time() - t0, 2)
            info["wrapper_type"] = type(pred).__name__
            model = getattr(pred, "model", pred)
            model = model.to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            info["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
            info["top_children"] = [n for n, _ in model.named_children()]
            # Inspect decoder layers for penultimate feature hook
            if hasattr(model, "decoder"):
                info["decoder_children"] = [(n, type(m).__name__) for n, m in model.decoder.named_children()]
            return pred, info
        except Exception as e:
            info[f"err_{repo}"] = str(e)
            print(f"[DSINE] Failed {repo}: {e}", flush=True)
    return None, info


def main() -> None:
    t_all = time.time()
    device = "cuda"
    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    out_dir = Path("/content/outputs_phase1a")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 1a Probe | GPU={torch.cuda.get_device_name(0)} | PyTorch={torch.__version__} | dtype={amp_dtype} ===", flush=True)

    # 1. Google Drive probe
    print("\n=== [1/5] Probing Google Drive 5TB Mount & I/O Speed ===", flush=True)
    drive_info = probe_google_drive()
    print(json.dumps(drive_info, indent=2), flush=True)

    # 2. Dataset schema probe
    print("\n=== [2/5] Probing Dataset Metadata (ADE20K / COCO / SUN397) ===", flush=True)
    ds_info = probe_datasets_schema()
    print(json.dumps(ds_info, indent=2), flush=True)

    # 3. Load all 5 teachers & probe SAM2.1 + DSINE feature shapes
    print("\n=== [3/5] Loading All 5 Giant Teachers ===", flush=True)
    from transformers import AutoModel, AutoModelForDepthEstimation, Sam2Model, SiglipModel

    models_info: Dict = {}

    t0 = time.time()
    siglip_vis = SiglipModel.from_pretrained("google/siglip-so400m-patch14-384", dtype=amp_dtype).vision_model.to(device).eval()
    for p in siglip_vis.parameters(): p.requires_grad_(False)
    models_info["T1_siglip"] = {"params_M": round(sum(p.numel() for p in siglip_vis.parameters()) / 1e6, 2), "load_sec": round(time.time() - t0, 1)}

    t0 = time.time()
    dinov2 = AutoModel.from_pretrained("facebook/dinov2-large", dtype=amp_dtype).to(device).eval()
    for p in dinov2.parameters(): p.requires_grad_(False)
    models_info["T2_dinov2"] = {"params_M": round(sum(p.numel() for p in dinov2.parameters()) / 1e6, 2), "load_sec": round(time.time() - t0, 1)}

    t0 = time.time()
    dav2 = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf", dtype=amp_dtype).to(device).eval()
    for p in dav2.parameters(): p.requires_grad_(False)
    models_info["T3_dav2"] = {"params_M": round(sum(p.numel() for p in dav2.parameters()) / 1e6, 2), "load_sec": round(time.time() - t0, 1)}

    t0 = time.time()
    sam2 = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large", dtype=amp_dtype).to(device).eval()
    for p in sam2.parameters(): p.requires_grad_(False)
    models_info["T4_sam2.1_hiera_l"] = {"params_M": round(sum(p.numel() for p in sam2.parameters()) / 1e6, 2), "load_sec": round(time.time() - t0, 1)}

    dsine_pred, dsine_info = load_dsine_teacher(device)
    models_info["T5_dsine"] = dsine_info

    torch.cuda.synchronize()
    models_info["all_5_teachers_vram_gb"] = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
    print(json.dumps(models_info, indent=2), flush=True)

    # Probe SAM2.1 get_image_embeddings at 512 vs 1024
    sam2_probe: Dict = {}
    with torch.no_grad():
        for res in (512, 1024):
            try:
                x = _norm(torch.rand(4, 3, res, res, device=device, dtype=amp_dtype), IMAGENET_MEAN, IMAGENET_STD)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                emb = sam2.get_image_embeddings(x)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                if isinstance(emb, (list, tuple)):
                    shapes = [list(e.shape) for e in emb]
                elif hasattr(emb, "shape"):
                    shapes = [list(emb.shape)]
                else:
                    shapes = [str(type(emb))]
                sam2_probe[f"res_{res}"] = {"ok": True, "shapes": shapes, "ms_b4": round(dt, 1)}
            except Exception as e:
                sam2_probe[f"res_{res}"] = {"ok": False, "error": str(e)}
    print("[SAM2.1 Probe]", json.dumps(sam2_probe, indent=2), flush=True)

    # Probe DSINE forward & find penultimate feature hook
    dsine_probe: Dict = {}
    dsine_hook_name: Optional[str] = None
    dsine_hook_cache: Dict[str, torch.Tensor] = {}
    if dsine_pred is not None:
        dsine_model = getattr(dsine_pred, "model", dsine_pred)
        # Attach probe hooks to all decoder Conv2d/Module children to see exact feature shapes!
        handles = []
        seen_shapes: List[Tuple[str, List[int]]] = []

        def make_hook(name: str):
            def _hk(_m, _inp, out):
                if isinstance(out, torch.Tensor) and out.ndim == 4:
                    seen_shapes.append((name, list(out.shape)))
                    dsine_hook_cache[name] = out.detach()
                elif isinstance(out, (list, tuple)) and len(out) > 0 and isinstance(out[-1], torch.Tensor) and out[-1].ndim == 4:
                    seen_shapes.append((name + "[-1]", list(out[-1].shape)))
                    dsine_hook_cache[name + "[-1]"] = out[-1].detach()
            return _hk

        for n, m in dsine_model.named_modules():
            if n.startswith("decoder") and n.count(".") <= 2:
                handles.append(m.register_forward_hook(make_hook(n)))

        with torch.no_grad():
            x_d = _norm(torch.rand(4, 3, 512, 512, device=device, dtype=torch.float32), IMAGENET_MEAN, IMAGENET_STD)
            try:
                if hasattr(dsine_pred, "infer_tensor"):
                    out_n = dsine_pred.infer_tensor(x_d)
                else:
                    # Try standard DSINE forward(img, intrins=...)
                    H, W = 512, 512
                    fx = fy = 512.0
                    intrins = torch.tensor([[fx, 0, W / 2.0], [0, fy, H / 2.0], [0, 0, 1.0]], device=device).unsqueeze(0).repeat(4, 1, 1)
                    out_n = dsine_model(x_d, intrins=intrins)
                out_shape = list(out_n[-1].shape) if isinstance(out_n, (list, tuple)) else list(out_n.shape)
                dsine_probe["ok"] = True
                dsine_probe["output_shape"] = out_shape
                dsine_probe["decoder_feature_shapes"] = seen_shapes[-25:]
            except Exception as e:
                dsine_probe["ok"] = False
                dsine_probe["error"] = str(e)

        for h in handles:
            h.remove()

        # Pick the finest high-channel (>=64, power-of-2 or 12*2^k) decoder feature before final 3-ch normal head
        for name, shp in reversed(seen_shapes):
            C = shp[1]
            if C in (64, 128, 192, 256, 384, 512) and shp[2] >= 32:
                dsine_hook_name = name
                dsine_probe["selected_hook"] = {"name": name, "shape": shp}
                break
        print("[DSINE Probe]", json.dumps(dsine_probe, indent=2), flush=True)

    # 4. Run 5-Teacher Extraction on 64 real ADE20K images -> Measure throughput, exact PHI-S, and INT8 fidelity!
    print("\n=== [4/5] Running 5-Teacher Extraction + PHI-S + INT8 Fidelity on 64 Real Images ===", flush=True)
    from datasets import load_dataset
    from torchvision import transforms

    tf = transforms.Compose([
        transforms.Resize((518, 518), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])
    ade = load_dataset("1aurent/ADE20K", split="train", streaming=True)
    real_imgs = []
    for row in ade:
        if len(real_imgs) >= 64:
            break
        im = row.get("image")
        if im is not None:
            real_imgs.append(tf(im.convert("RGB")))
    imgs_64 = torch.stack(real_imgs, dim=0)  # [64, 3, 518, 518]

    # Attach chosen DSINE hook
    dsine_captured: Dict[str, torch.Tensor] = {}
    dsine_handle = None
    if dsine_pred is not None and dsine_hook_name is not None:
        base_name = dsine_hook_name.replace("[-1]", "")
        use_last = dsine_hook_name.endswith("[-1]")
        dsine_model = getattr(dsine_pred, "model", dsine_pred)
        target_mod = dict(dsine_model.named_modules())[base_name]

        def _cap(_m, _inp, out):
            t = out[-1] if (use_last and isinstance(out, (list, tuple))) else out
            dsine_captured["feat"] = t.detach()

        dsine_handle = target_mod.register_forward_hook(_cap)

    sam_res = 1024 if not sam2_probe.get("res_512", {}).get("ok", False) else 512
    # Wait: check if res_512 worked cleanly AND produced 256-ch FPN feature
    if sam2_probe.get("res_512", {}).get("ok"):
        sam_res = 512
    else:
        sam_res = 1024

    all_feats: Dict[str, List[torch.Tensor]] = {}
    batch_size = 8
    torch.cuda.synchronize()
    t_ext0 = time.perf_counter()

    with torch.no_grad():
        for i in range(0, 64, batch_size):
            xb = imgs_64[i : i + batch_size].to(device)  # [B, 3, 518, 518] in [0, 1]
            batch_f: Dict[str, torch.Tensor] = {}

            # T1: SigLIP @ 384
            x_sig = F.interpolate(xb, size=(384, 384), mode="bicubic", align_corners=False).clamp(0, 1)
            x_sig = _norm(x_sig, SIGLIP_MEAN, SIGLIP_STD).to(amp_dtype)
            out_s = siglip_vis(pixel_values=x_sig)
            batch_f["siglip_sum"] = out_s.pooler_output.float()
            B, N, C = out_s.last_hidden_state.shape
            gs = int(round(N ** 0.5))
            batch_f["siglip_pat"] = out_s.last_hidden_state.float().view(B, gs, gs, C)

            # T2 + T3: DINOv2-Large + DA-V2-Large @ 518 (shared tensor!)
            x_518 = _norm(xb, IMAGENET_MEAN, IMAGENET_STD).to(amp_dtype)
            out_d = dinov2(pixel_values=x_518, output_hidden_states=True)
            batch_f["dino_cls"] = out_d.last_hidden_state[:, 0].float()
            pat_d = out_d.last_hidden_state[:, 1:].float()
            gd = int(round(pat_d.shape[1] ** 0.5))
            batch_f["dino_pat"] = pat_d.view(B, gd, gd, pat_d.shape[-1])
            mid_d = out_d.hidden_states[16][:, 1:].float()
            batch_f["dino_mid"] = mid_d.view(B, gd, gd, mid_d.shape[-1])

            ph = pw = 518 // 14  # 37
            bb_v2 = dav2.backbone(x_518)
            neck_v2 = dav2.neck(bb_v2.feature_maps, patch_height=ph, patch_width=pw)
            finest_v2 = neck_v2[-1].float()
            batch_f["dav2_pat"] = F.adaptive_avg_pool2d(finest_v2, (48, 48)).permute(0, 2, 3, 1).contiguous()

            # T4: SAM2.1-Hiera-Large
            x_sam = F.interpolate(xb, size=(sam_res, sam_res), mode="bicubic", align_corners=False).clamp(0, 1)
            x_sam = _norm(x_sam, IMAGENET_MEAN, IMAGENET_STD).to(amp_dtype)
            sam_embs = sam2.get_image_embeddings(x_sam)
            sam_top = sam_embs[-1].float() if isinstance(sam_embs, (list, tuple)) else sam_embs.float()
            batch_f["sam_pat"] = F.adaptive_avg_pool2d(sam_top, (48, 48)).permute(0, 2, 3, 1).contiguous()

            # T5: DSINE
            if dsine_pred is not None and dsine_handle is not None:
                x_ds = F.interpolate(xb, size=(512, 512), mode="bicubic", align_corners=False).clamp(0, 1)
                x_ds = _norm(x_ds, IMAGENET_MEAN, IMAGENET_STD).float()
                if hasattr(dsine_pred, "infer_tensor"):
                    out_n = dsine_pred.infer_tensor(x_ds)
                else:
                    fx = fy = 512.0
                    intrins = torch.tensor([[fx, 0, 256.0], [0, fy, 256.0], [0, 0, 1.0]], device=device).unsqueeze(0).repeat(B, 1, 1)
                    out_n = getattr(dsine_pred, "model", dsine_pred)(x_ds, intrins=intrins)
                if "feat" in dsine_captured:
                    f_ds = dsine_captured["feat"].float()
                    batch_f["dsine_pat"] = F.adaptive_avg_pool2d(f_ds, (48, 48)).permute(0, 2, 3, 1).contiguous()
                nrm_t = (out_n[-1] if isinstance(out_n, (list, tuple)) else out_n)[:, :3].float()
                nrm_p = F.normalize(F.adaptive_avg_pool2d(nrm_t, (48, 48)), dim=1)
                batch_f["dsine_nrm"] = nrm_p.permute(0, 2, 3, 1).contiguous()

            for k, v in batch_f.items():
                all_feats.setdefault(k, []).append(v.cpu())

    torch.cuda.synchronize()
    ext_sec = time.perf_counter() - t_ext0
    imgs_per_sec = 64.0 / ext_sec
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    if dsine_handle is not None:
        dsine_handle.remove()

    # 5. Compute exact PHI-S verification + INT8 fidelity + exact storage math
    print("\n=== [5/5] Verifying Exact PHI-S & INT8 Fidelity Across All 5 Teachers ===", flush=True)
    feat_report: Dict = {}
    total_bytes_per_sample = 0

    for k, chunks in all_feats.items():
        full = torch.cat(chunks, dim=0)  # [64, ..., C]
        shp = list(full.shape[1:])
        C = shp[-1]
        is_summary = full.ndim == 2

        if k == "dsine_nrm":
            # 3-channel unit normal field stored in fp16 (tiny: 48x48x3x2 = 13.8 KB)
            b_per_sample = int(np.prod(shp) * 2)
            total_bytes_per_sample += b_per_sample
            feat_report[k] = {"shape": shp, "storage": "fp16", "kb_per_sample": round(b_per_sample / 1024.0, 2)}
            continue

        # PHI-S exactness check
        acc = RunningFeatureStats(C)
        flat = full[:, ::2, ::2, :].reshape(-1, C) if full.ndim == 4 else full
        acc.update(flat)
        mean, cov = acc.finalize()
        pr = fit_phis_from_stats(mean, cov)
        chk = verify_phis_exactness(flat[:2048], pr)

        # INT8 fidelity check (spatial -> int8+fp16 scale; summary -> fp16 lossless)
        if is_summary:
            b_per_sample = int(C * 2)
            q_cos = 1.0
            storage = "fp16_lossless"
        else:
            q, sc = quantize_int8_per_token(full)
            recon = dequantize_int8_per_token(q, sc)
            q_cos = float(F.cosine_similarity(full.reshape(-1, C), recon.reshape(-1, C), dim=-1).mean().item())
            # Also check cosine fidelity inside PHI-S space!
            z_orig = pr.forward(full[:8].reshape(-1, C))
            z_rec = pr.forward(recon[:8].reshape(-1, C))
            phis_q_cos = float(F.cosine_similarity(z_orig, z_rec, dim=-1).mean().item())
            b_per_sample = int(np.prod(shp) * 1 + np.prod(shp[:-1]) * 2)
            storage = "int8_per_token"

        total_bytes_per_sample += b_per_sample
        entry = {
            "shape": shp,
            "storage": storage,
            "kb_per_sample": round(b_per_sample / 1024.0, 1),
            "phi_sq_mean_var": round(pr.raw_var_mean, 4),
            "phis_max_cos_err": chk["max_cosine_err"],
            "phis_max_inv_err": chk["max_inverse_err"],
            "int8_raw_cos": round(q_cos, 6),
        }
        if not is_summary:
            entry["int8_phis_cos"] = round(phis_q_cos, 6)
        feat_report[k] = entry

    mb_per_sample = total_bytes_per_sample / (1024 ** 2)
    est_60k_gb = mb_per_sample * 60000 / 1024.0
    est_60k_hrs = 60000.0 / max(0.1, imgs_per_sec) / 3600.0

    report = {
        "gpu_name": torch.cuda.get_device_name(0),
        "amp_dtype": str(amp_dtype),
        "total_probe_sec": round(time.time() - t_all, 1),
        "google_drive": drive_info,
        "datasets_schema": ds_info,
        "models_info": models_info,
        "sam2_probe": sam2_probe,
        "sam2_selected_res": sam_res,
        "dsine_probe": dsine_probe,
        "throughput": {
            "batch_size": batch_size,
            "extract_64_imgs_sec": round(ext_sec, 2),
            "imgs_per_sec_all_5_teachers": round(imgs_per_sec, 2),
            "peak_vram_gb": peak_vram_gb,
            "est_60k_samples_hours_this_gpu": round(est_60k_hrs, 2),
        },
        "storage_math": {
            "mb_per_sample_features_only": round(mb_per_sample, 2),
            "est_60k_samples_gb_plus_jpeg": round(est_60k_gb + 60000 * 0.06 / 1024.0, 1),
        },
        "features_phis_and_int8": feat_report,
    }
    (out_dir / "phase1a_probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PHASE 1A PROBE REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
