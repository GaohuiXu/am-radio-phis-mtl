"""
Day-1 Colab Probe & Diagnostic Script for v1 (AM-RADIO + PHI-S -> ViT-Small).

Runs in ~3-5 minutes on Colab L4 (<0.2 CU) to verify EVERY assumption before
spending training compute:
  1. Hardware / PyTorch / BF16 / VRAM check
  2. Dataset availability & exact schemas:
       - Stage 2 MTL eval/train: tanganke/nyuv2 (seg + depth + normals)
       - Stage 1 unlabeled pool candidates: ADE20K (1aurent/ADE20K or scene_parse_150)
       - Zero-shot eval: frgfm/imagenette or timm/oxford-iiit-pet
  3. All 3 giant heterogeneous teachers + ViT-Small student loading & VRAM/speed:
       - T1: google/siglip-so400m-patch14-384 (400M, summary + spatial 1152-d)
       - T2: facebook/dinov2-large            (304M, cls + spatial 1024-d)
       - T3: depth-anything/Depth-Anything-V2-Large-hf (335M, DPT neck 256-d)
       - Student: timm vit_small_patch16_224 (dynamic_img_size=True, 22M)
  4. Real activation variance disparity, pairwise CKA, and Theorem 2.1 PHI-S
     exactness verification on 128 real images.

Outputs: /content/day1_probe_report.json
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")
from phis import RunningFeatureStats, fit_phis_from_stats, linear_cka, verify_phis_exactness


def section(title: str) -> None:
    print(f"\n{'='*72}\n  {title}\n{'='*72}", flush=True)


def main() -> None:
    report = {"hardware": {}, "datasets": {}, "models": {}, "features": {}, "phis": {}, "cka": {}}

    section("1. Hardware & Environment")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    report["hardware"] = {
        "device": str(device),
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "bf16_supported": bf16_ok,
        "torch_version": torch.__version__,
    }
    print(json.dumps(report["hardware"], indent=2), flush=True)

    import timm
    import transformers
    from datasets import load_dataset
    from PIL import Image
    from torchvision import transforms

    print(f"timm={timm.__version__}, transformers={transformers.__version__}", flush=True)

    section("2. Datasets Probe")
    # 2a. NYUv2-MTL (seg + depth + normals)
    t0 = time.time()
    nyu = load_dataset("tanganke/nyuv2")
    nyu_info = {
        "splits": {k: len(v) for k, v in nyu.items()},
        "columns": list(nyu["train"].column_names),
        "load_sec": round(time.time() - t0, 2),
    }
    sample = nyu["train"][0]
    for col in nyu_info["columns"]:
        val = sample[col]
        if hasattr(val, "size"):
            nyu_info[f"sample_{col}"] = f"PIL {val.mode} {val.size}"
        else:
            arr = torch.as_tensor(val)
            nyu_info[f"sample_{col}"] = (
                f"tensor shape={tuple(arr.shape)} dtype={arr.dtype} "
                f"min={float(arr.float().min()):.4f} max={float(arr.float().max()):.4f}"
            )
    report["datasets"]["tanganke/nyuv2"] = nyu_info
    print("tanganke/nyuv2:", json.dumps(nyu_info, indent=2), flush=True)

    # 2b. Verified pure-Parquet datasets (streaming check)
    for ds_name, kw in [
        ("1aurent/ADE20K", {"split": "train", "streaming": True}),
        ("detection-datasets/coco", {"split": "train", "streaming": True}),
        ("timm/oxford-iiit-pet", {"split": "test", "streaming": True}),
    ]:
        try:
            t0 = time.time()
            ds = load_dataset(ds_name, **kw)
            item = next(iter(ds))
            cols = list(item.keys())
            img_info = None
            for k in ["image", "img"]:
                if k in item and hasattr(item[k], "size"):
                    img_info = f"{k}: PIL {item[k].mode} {item[k].size}"
            report["datasets"][ds_name] = {
                "ok": True,
                "columns": cols,
                "img": img_info,
                "probe_sec": round(time.time() - t0, 2),
            }
            print(f"[OK] {ds_name}: cols={cols}, {img_info}", flush=True)
        except Exception as e:
            report["datasets"][ds_name] = {"ok": False, "error": str(e)[:200]}
            print(f"[FAIL] {ds_name}: {str(e)[:160]}", flush=True)

    section("3. Loading 3 Heterogeneous Giant Teachers + ViT-Small Student")
    from transformers import AutoImageProcessor, AutoModel, AutoModelForDepthEstimation, SiglipModel

    cc_major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    report["hardware"]["selected_amp_dtype"] = str(dtype)

    def count_params_m(m: torch.nn.Module) -> float:
        return round(sum(p.numel() for p in m.parameters()) / 1e6, 2)

    # T1: SigLIP-SO400M (vision tower only for distillation; text tower kept for zero-shot check)
    t0 = time.time()
    siglip_full = SiglipModel.from_pretrained("google/siglip-so400m-patch14-384", dtype=dtype).to(device).eval()
    siglip_vis = siglip_full.vision_model
    report["models"]["siglip_vision"] = {"params_M": count_params_m(siglip_vis), "load_sec": round(time.time() - t0, 1)}
    print(f"Loaded SigLIP vision: {report['models']['siglip_vision']}", flush=True)

    # T2: DINOv2-Large
    t0 = time.time()
    dinov2 = AutoModel.from_pretrained("facebook/dinov2-large", dtype=dtype).to(device).eval()
    report["models"]["dinov2_large"] = {"params_M": count_params_m(dinov2), "load_sec": round(time.time() - t0, 1)}
    print(f"Loaded DINOv2-Large: {report['models']['dinov2_large']}", flush=True)

    # T3: Depth-Anything-V2-Large-hf (DPT neck fused geometric feature)
    t0 = time.time()
    dav2 = AutoModelForDepthEstimation.from_pretrained(
        "depth-anything/Depth-Anything-V2-Large-hf", dtype=dtype
    ).to(device).eval()
    report["models"]["depth_anything_v2_large"] = {"params_M": count_params_m(dav2), "load_sec": round(time.time() - t0, 1)}
    print(f"Loaded Depth-Anything-V2-Large: {report['models']['depth_anything_v2_large']}", flush=True)

    # Student: ViT-Small (dynamic_img_size=True)
    t0 = time.time()
    student = timm.create_model(
        "vit_small_patch16_224",
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    ).to(device).eval()
    report["models"]["student_vit_small"] = {"params_M": count_params_m(student), "load_sec": round(time.time() - t0, 1)}
    print(f"Loaded Student ViT-Small: {report['models']['student_vit_small']}", flush=True)

    vram_loaded_gb = torch.cuda.memory_allocated() / (1024**3)
    report["models"]["all_models_vram_gb"] = round(vram_loaded_gb, 2)
    print(f"All 3 Teachers + Student VRAM footprint: {vram_loaded_gb:.2f} GB", flush=True)

    section("4. Feature Extraction, Throughput, CKA & PHI-S Exactness (128 Real NYUv2 Images)")
    # Build 128 real RGB images from NYUv2 train split
    imgs = []
    for i in range(128):
        raw = nyu["train"][i]["image"]
        if not isinstance(raw, Image.Image):
            arr = torch.as_tensor(raw).numpy()
            if arr.shape[0] == 3 and arr.ndim == 3:
                arr = arr.transpose(1, 2, 0)
            if arr.max() <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype("uint8")
            else:
                arr = arr.astype("uint8")
            raw = Image.fromarray(arr)
        imgs.append(raw.convert("RGB"))

    tf_siglip = transforms.Compose([
        transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
    tf_imnet = transforms.Compose([
        transforms.Resize((336, 336), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    tf_student = transforms.Compose([
        transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    # Accumulators
    stats = {
        "siglip_sum": RunningFeatureStats(1152),
        "siglip_pat": RunningFeatureStats(1152),
        "dino_cls": RunningFeatureStats(1024),
        "dino_pat": RunningFeatureStats(1024),
        "dav2_neck": RunningFeatureStats(256),
    }
    pooled_for_cka = {k: [] for k in ["siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dav2_neck", "student_init"]}
    sample_feats = {k: [] for k in stats.keys()}

    bs = 16
    torch.cuda.synchronize()
    t_fwd = time.time()
    with torch.no_grad():
        for start in range(0, len(imgs), bs):
            batch_imgs = imgs[start : start + bs]
            x_sig = torch.stack([tf_siglip(im) for im in batch_imgs]).to(device, dtype=dtype)
            x_imp = torch.stack([tf_imnet(im) for im in batch_imgs]).to(device, dtype=dtype)
            x_stu = torch.stack([tf_student(im) for im in batch_imgs]).to(device, dtype=torch.float32)

            # T1: SigLIP
            out_sig = siglip_vis(pixel_values=x_sig)
            sig_sum = out_sig.pooler_output.float()          # [B, 1152]
            sig_pat = out_sig.last_hidden_state.float()      # [B, 729, 1152] (27x27)

            # T2: DINOv2-Large
            out_dino = dinov2(pixel_values=x_imp)
            dino_cls = out_dino.last_hidden_state[:, 0].float()   # [B, 1024]
            dino_pat = out_dino.last_hidden_state[:, 1:].float()  # [B, 576, 1024] (24x24)

            # T3: Depth-Anything-V2-Large -> DPT neck fused features!
            # Inspect backbone -> neck -> finest fused feature map [B, 256, H', W']
            ph, pw = x_imp.shape[-2] // 14, x_imp.shape[-1] // 14
            da_backbone_out = dav2.backbone(x_imp)
            da_neck_out = dav2.neck(da_backbone_out.feature_maps, patch_height=ph, patch_width=pw)
            # Last fused tensor from DPT neck has highest spatial res & C=256
            da_feat = da_neck_out[-1].float()  # [B, 256, H_d, W_d]
            da_feat_ds = F.adaptive_avg_pool2d(da_feat, (24, 24))  # [B, 256, 24, 24]
            da_pat = da_feat_ds.flatten(2).transpose(1, 2)         # [B, 576, 256]

            # Student init
            stu_tok = student.forward_features(x_stu)  # [B, 1 + 24*24, 384]
            stu_pool = stu_tok[:, 1:].mean(dim=1).float()

            if start == 0:
                report["features"]["shapes"] = {
                    "siglip_sum": list(sig_sum.shape),
                    "siglip_pat": list(sig_pat.shape),
                    "dino_cls": list(dino_cls.shape),
                    "dino_pat": list(dino_pat.shape),
                    "dav2_neck_raw": list(da_feat.shape),
                    "dav2_pat_24x24": list(da_pat.shape),
                    "student_tokens": list(stu_tok.shape),
                }
                print("Feature shapes:", json.dumps(report["features"]["shapes"], indent=2), flush=True)

            # Update running stats (subsample spatial tokens 1/4 for fast covariance check)
            stats["siglip_sum"].update(sig_sum)
            stats["siglip_pat"].update(sig_pat[:, ::4, :])
            stats["dino_cls"].update(dino_cls)
            stats["dino_pat"].update(dino_pat[:, ::4, :])
            stats["dav2_neck"].update(da_pat[:, ::4, :])

            pooled_for_cka["siglip_sum"].append(sig_sum.cpu())
            pooled_for_cka["siglip_pat"].append(sig_pat.mean(dim=1).cpu())
            pooled_for_cka["dino_cls"].append(dino_cls.cpu())
            pooled_for_cka["dino_pat"].append(dino_pat.mean(dim=1).cpu())
            pooled_for_cka["dav2_neck"].append(da_pat.mean(dim=1).cpu())
            pooled_for_cka["student_init"].append(stu_pool.cpu())

            if start % 32 == 0:
                print(f"  processed {min(start + bs, len(imgs))}/{len(imgs)} imgs ({time.time()-t_fwd:.1f}s)", flush=True)

            if start < 32:
                sample_feats["siglip_sum"].append(sig_sum.cpu())
                sample_feats["siglip_pat"].append(sig_pat[:, ::8, :].reshape(-1, 1152).cpu())
                sample_feats["dino_cls"].append(dino_cls.cpu())
                sample_feats["dino_pat"].append(dino_pat[:, ::8, :].reshape(-1, 1024).cpu())
                sample_feats["dav2_neck"].append(da_pat[:, ::8, :].reshape(-1, 256).cpu())

    torch.cuda.synchronize()
    dt = time.time() - t_fwd
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    report["features"]["throughput_imgs_per_sec"] = round(len(imgs) / dt, 2)
    report["features"]["peak_vram_gb"] = round(peak_gb, 2)
    print(f"3 Teachers + Student combined forward throughput: {len(imgs)/dt:.2f} imgs/s, peak VRAM: {peak_gb:.2f} GB", flush=True)

    # Fit PHI-S and verify Theorem 2.1 exactness on each teacher!
    for name, acc in stats.items():
        mean, cov = acc.finalize()
        params = fit_phis_from_stats(mean, cov)
        # Verify on full stats sample
        sample_x = torch.cat(sample_feats[name], dim=0)
        # Note: exact unit variance holds on the exact distribution used to fit; verify both on fit & sample
        check = verify_phis_exactness(sample_x, params)
        report["phis"][name] = {
            "dim": int(mean.shape[0]),
            "phi": round(params.phi, 5),
            "phi_sq_mean_var": round(params.raw_var_mean, 5),
            "raw_var_min": round(params.raw_var_min, 6),
            "raw_var_max": round(params.raw_var_max, 4),
            "max_cosine_err": round(check["max_cosine_err"], 7),
            "max_inverse_err": round(check["max_inverse_err"], 6),
            "sample_z_var_mean": round(check["z_var_mean"], 4),
        }
        print(f"PHI-S [{name:10s}]: phi²={params.raw_var_mean:.5f}, raw_var=[{params.raw_var_min:.5f}, {params.raw_var_max:.2f}], "
              f"cos_err={check['max_cosine_err']:.2e}, inv_err={check['max_inverse_err']:.2e}", flush=True)

    # Pairwise CKA across teachers and un-distilled student
    keys = list(pooled_for_cka.keys())
    mats = {k: torch.cat(v, dim=0) for k, v in pooled_for_cka.items()}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            val = linear_cka(mats[k1], mats[k2])
            report["cka"][f"{k1} ~ {k2}"] = round(val, 4)
    print("\nPairwise Linear CKA (128 NYUv2 images):", json.dumps(report["cka"], indent=2), flush=True)

    os.makedirs("/content/day1_out", exist_ok=True)
    out_path = "/content/day1_out/day1_probe_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved report to {out_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
