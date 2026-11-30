"""
Day 4-5 Master Stage 2 Orchestrator (All 7 Arms + FLOPs Profiler + Coarse Zero-Shot + Multi-Task Visual Demo).

Runs cleanly in ONE Colab L4/T4 session (~45 min on L4, ~1.5 CU):
  1. Loads tanganke/nyuv2 ONCE into RAM (795 train / 654 test, 288x384).
  2. Trains & evaluates all 7 strict-protocol arms (fixed 60 epochs, last.pt on test):
       - E0_init_frozen     : Un-distilled IN1k ViT-Small frozen + 3 independent LiteDPTHead
       - E0_st_full_ft      : 3x independent full-finetuned single-task ViT-Small (upper bound)
       - E1_mtl_joint_naive : Traditional hard-shared 1x ViT-Small + 3 heads equal-sum joint
       - E2_raw_mse_frozen  : Stage 1 E2 (no PHI-S) backbone frozen + 3 independent LiteDPTHead
       - E3_phis_frozen     : Stage 1 E3 (AM-RADIO + exact PHI-S) backbone frozen + 3 independent LiteDPTHead
       - E4_phis_lora       : Stage 1 E3 backbone frozen + per-task LoRA (rank=8, blocks 8-11) + LiteDPTHead
       - E4_phis_joint_bal  : Stage 1 E3 backbone + 5-ep warmup + 0.1x bb lr + per-task grad norm joint
  3. Profiles exact Params (M) & GFLOPs@288x384 (single-task 3x vs unified 1x student).
  4. Evaluates coarse-grained Zero-Shot Open-Vocab Top-1 on CIFAR-10 (10 natural classes, 1k test imgs)
     for E2 vs E3 vs SigLIP-SO400M teacher (0 Stage 2 training!).
  5. Generates 4-capability single-forward-pass Demo PNG grids on fixed NYUv2 test frames [0, 150, 320, 500].

Outputs saved in /content/outputs_stage2/
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from demo_visualize import render_demo_grid
from eval_utils import compute_delta_m, profile_model_flops
from phis import PHISParams
from stage2_mtl import LiteDPTHead, inject_lora_into_vit
from student_radio import MLPAdaptor, RADIOViTSmall
from train_stage2 import (
    NYUv2MTLDataset,
    load_student_backbone,
    seed_everything,
    train_joint_mtl,
    train_single_task_head,
)


class _SingleTaskWrapper(nn.Module):
    def __init__(self, out_ch: int):
        super().__init__()
        self.bb = RADIOViTSmall(pretrained=False)
        self.head = LiteDPTHead(384, 128, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pyr = self.bb.forward_backbone(x, return_pyramid=True)["pyramid"]
        return self.head(pyr, x.shape[-2:])


class _UnifiedMTLWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = RADIOViTSmall(pretrained=False)
        self.seg = LiteDPTHead(384, 128, 13)
        self.depth = LiteDPTHead(384, 128, 1)
        self.normal = LiteDPTHead(384, 128, 3)

    def forward(self, x: torch.Tensor):
        pyr = self.bb.forward_backbone(x, return_pyramid=True)["pyramid"]
        hw = x.shape[-2:]
        return self.seg(pyr, hw), self.depth(pyr, hw), self.normal(pyr, hw)


@torch.no_grad()
def evaluate_zeroshot_cifar10_and_tags(
    e2_ckpt_path: str,
    e3_ckpt_path: str,
    phis_stats_path: str,
    demo_imgs_01: List[torch.Tensor],
    device: str = "cuda",
) -> tuple[Dict, List[str]]:
    """
    1. Evaluate Zero-Shot 10-class natural object accuracy (CIFAR-10, 1000 test imgs)
       for E2 vs E3 vs SigLIP-SO400M teacher (zero Stage 2 training!).
    2. Compute Zero-Shot open-vocab indoor scene tags for our 4 NYUv2 demo frames
       using E3's ViT-Small + SigLIP Adaptor + PHI-S inverse + frozen SigLIP Text Encoder.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer, SiglipModel

    cc_major, _ = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    siglip = SiglipModel.from_pretrained("google/siglip-so400m-patch14-384", dtype=dtype).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained("google/siglip-so400m-patch14-384")

    def encode_texts(prompts: List[str]) -> torch.Tensor:
        inputs = tokenizer(prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
        raw = siglip.get_text_features(**inputs)
        txt = (raw.pooler_output if hasattr(raw, "pooler_output") else raw).float()
        return F.normalize(txt, dim=-1)

    phis_raw = torch.load(phis_stats_path, map_location="cpu", weights_only=False)
    phis_sig = PHISParams.from_state_dict(phis_raw["params"]["siglip_sum"]).to(device)

    def load_s1(ckpt_path: str):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bb = RADIOViTSmall(pretrained=False).to(device).eval()
        bb.load_state_dict(ck["backbone_state_dict"], strict=True)
        adp = MLPAdaptor(384, 1152, hidden_dim=1024).to(device).eval()
        adp.load_state_dict(ck["siglip_sum_adaptor"], strict=True)
        return bb, adp

    bb_e2, adp_e2 = load_s1(e2_ckpt_path)
    bb_e3, adp_e3 = load_s1(e3_ckpt_path)

    # Zero-Shot on uoft-cs/cifar10 (1000 test imgs)
    zs_res = {}
    try:
        ds = load_dataset("uoft-cs/cifar10", split="test").shuffle(seed=20261123).select(range(1000))
        names = ds.features["label"].names
        prompts = [f"a photo of a {n}." for n in names]
        txt_emb = encode_texts(prompts)  # [10, 1152]

        tf = transforms.Compose([
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

        class _CDS(Dataset):
            def __len__(self): return len(ds)
            def __getitem__(self, i):
                row = ds[i]
                im = row.get("img") or row.get("image")
                return tf(im.convert("RGB")), int(row["label"])

        dl = DataLoader(_CDS(), batch_size=32, shuffle=False, num_workers=2)
        c_t, c_e2, c_e3, tot = 0, 0, 0, 0
        for imgs, labels in dl:
            imgs = imgs.to(device)
            # Teacher
            xs = (imgs - 0.5) / 0.5
            te = F.normalize(siglip.vision_model(pixel_values=xs.to(dtype)).pooler_output.float(), dim=-1)
            c_t += int(((te @ txt_emb.T).argmax(-1).cpu() == labels).sum().item())
            # E2 (raw space)
            s2 = F.normalize(adp_e2(bb_e2.forward_backbone(imgs)["summary"]).float(), dim=-1)
            c_e2 += int(((s2 @ txt_emb.T).argmax(-1).cpu() == labels).sum().item())
            # E3 (PHI-S -> lossless inverse -> raw hypersphere!)
            s3 = phis_sig.inverse(adp_e3(bb_e3.forward_backbone(imgs)["summary"]).float())
            s3 = F.normalize(s3, dim=-1)
            c_e3 += int(((s3 @ txt_emb.T).argmax(-1).cpu() == labels).sum().item())
            tot += len(labels)

        zs_res = {
            "dataset": "uoft-cs/cifar10 (1000 test imgs, 10 classes)",
            "teacher_siglip_top1": round(100.0 * c_t / tot, 2),
            "E2_raw_mse_top1": round(100.0 * c_e2 / tot, 2),
            "E3_phis_dual_top1": round(100.0 * c_e3 / tot, 2),
            "E3_retention_pct": round(100.0 * c_e3 / max(1, c_t), 2),
        }
        print(f"[ZeroShot CIFAR-10] {zs_res}", flush=True)
    except Exception as e:
        zs_res = {"error": str(e)}
        print(f"[ZeroShot CIFAR-10] skipped due to: {e}", flush=True)

    # Compute zero-shot indoor scene/object tags for our 4 NYUv2 demo frames using E3
    indoor_concepts = [
        "bedroom with a bed", "living room with sofa", "kitchen counters",
        "bathroom sink and toilet", "office desk and chair", "dining table",
        "bookshelf with books", "classroom or lecture hall", "hallway corridor",
        "television and cabinet", "window with curtains", "wooden floor",
    ]
    indoor_prompts = [f"an indoor photo of a {c}." for c in indoor_concepts]
    indoor_txt = encode_texts(indoor_prompts)
    tags: List[str] = []
    for im01 in demo_imgs_01:
        x = F.interpolate(im01.unsqueeze(0).to(device), size=(384, 384), mode="bilinear", align_corners=False)
        emb = phis_sig.inverse(adp_e3(bb_e3.forward_backbone(x)["summary"]).float())
        emb = F.normalize(emb, dim=-1)
        scores = (emb @ indoor_txt.T)[0]
        top2 = scores.topk(2).indices.tolist()
        tags.append("ZS: " + " | ".join(indoor_concepts[i] for i in top2))

    # Free teacher VRAM
    del siglip, bb_e2, adp_e2, bb_e3, adp_e3
    torch.cuda.empty_cache()
    return zs_res, tags


@torch.no_grad()
def generate_demo_png(
    test_ds: NYUv2MTLDataset,
    demo_indices: List[int],
    zs_tags: List[str],
    backbone_ckpt: str,
    stage2_dir: Path,
    mode: str,
    out_png: str,
    title: str,
    device: str = "cuda",
) -> None:
    if mode == "joint":
        ck = torch.load(stage2_dir / "joint_last.pt", map_location="cpu", weights_only=False)
        bb = RADIOViTSmall(pretrained=False).to(device).eval()
        bb.load_state_dict(ck["backbone_state_dict"])
        heads = nn.ModuleDict({
            "seg": LiteDPTHead(384, 128, 13),
            "depth": LiteDPTHead(384, 128, 1),
            "normal": LiteDPTHead(384, 128, 3),
        }).to(device).eval()
        heads.load_state_dict(ck["heads_state_dict"])
    else:
        bb = load_student_backbone(backbone_ckpt, device).eval()
        heads = nn.ModuleDict({
            "seg": LiteDPTHead(384, 128, 13),
            "depth": LiteDPTHead(384, 128, 1),
            "normal": LiteDPTHead(384, 128, 3),
        }).to(device).eval()
        for t in ("seg", "depth", "normal"):
            ck = torch.load(stage2_dir / f"{t}_last.pt", map_location="cpu", weights_only=False)
            heads[t].load_state_dict(ck["head_state_dict"])

    samples = []
    for idx, tag in zip(demo_indices, zs_tags):
        item = test_ds[idx]
        x = item["image"].unsqueeze(0).to(device)
        hw = x.shape[-2:]
        pyr = bb.forward_backbone(x, return_pyramid=True)["pyramid"]
        p_seg = heads["seg"](pyr, hw).argmax(dim=1)[0].cpu().numpy()
        p_dep = F.softplus(heads["depth"](pyr, hw))[0, 0].cpu().numpy()
        p_nrm = F.normalize(heads["normal"](pyr, hw), dim=1)[0].cpu().numpy()
        samples.append({
            "rgb": item["image"].permute(1, 2, 0).numpy(),
            "gt_seg": item["seg"].numpy(),
            "pred_seg": p_seg,
            "gt_dep": item["depth"].numpy(),
            "pred_dep": p_dep,
            "gt_nrm": item["normal"].numpy(),
            "pred_nrm": p_nrm,
            "zs_tags": tag,
        })
    render_demo_grid(samples, out_png, title=title)


def main() -> None:
    t_all = time.time()
    device = "cuda"
    out_root = Path("/content/outputs_stage2")
    out_root.mkdir(parents=True, exist_ok=True)

    e3_ckpt = "/content/stage1_ckpts/E3_student_last.pt"
    e2_ckpt = "/content/stage1_ckpts/E2_student_last.pt"
    phis_path = "/content/stage1_ckpts/phis_stats.pt"

    print("=== [1/4] Profiling Model Params & GFLOPs @ 288x384 ===", flush=True)
    st_seg = profile_model_flops(_SingleTaskWrapper(13).to(device), (1, 3, 288, 384))
    st_dep = profile_model_flops(_SingleTaskWrapper(1).to(device), (1, 3, 288, 384))
    st_nrm = profile_model_flops(_SingleTaskWrapper(3).to(device), (1, 3, 288, 384))
    unified = profile_model_flops(_UnifiedMTLWrapper().to(device), (1, 3, 288, 384))
    st_sum_params = round(st_seg["params_M"] + st_dep["params_M"] + st_nrm["params_M"], 2)
    st_sum_gflops = round(st_seg["gflops"] + st_dep["gflops"] + st_nrm["gflops"], 2)
    flops_report = {
        "teachers_3x_params_M": 1067.92,
        "single_task_3x_vit_small": {"params_M": st_sum_params, "gflops": st_sum_gflops, "each": {"seg": st_seg, "depth": st_dep, "normal": st_nrm}},
        "unified_1x_vit_small_mtl": unified,
        "savings_vs_3x_small_params_pct": round((1.0 - unified["params_M"] / st_sum_params) * 100.0, 2),
        "savings_vs_3x_small_gflops_pct": round((1.0 - unified["gflops"] / st_sum_gflops) * 100.0, 2),
        "compression_vs_3x_teachers_params_x": round(1067.92 / unified["params_M"], 1),
    }
    print(json.dumps(flops_report, indent=2), flush=True)

    print("\n=== [2/4] Loading tanganke/nyuv2 ONCE into RAM ===", flush=True)
    from datasets import load_dataset
    nyu = load_dataset("tanganke/nyuv2")
    test_key = "val" if "val" in nyu else "test"
    train_ds = NYUv2MTLDataset(nyu["train"], is_train=True)
    test_ds = NYUv2MTLDataset(nyu[test_key], is_train=False)
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    test_dl = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    print(f"NYUv2 ready: train={len(train_ds)}, test={len(test_ds)}", flush=True)

    print("\n=== [3/4] Running All 7 Stage 2 Arms (60 epochs, seed=42, last.pt strictly) ===", flush=True)
    arm_specs = [
        ("E0_init_frozen", "frozen", None, 1e-3, 1e-4),
        ("E2_raw_mse_frozen", "frozen", e2_ckpt, 1e-3, 1e-4),
        ("E3_phis_frozen", "frozen", e3_ckpt, 1e-3, 1e-4),
        ("E4_phis_lora", "frozen_lora", e3_ckpt, 1e-3, 1e-4),
        ("E1_mtl_joint_naive", "joint_naive", None, 1e-3, 1e-4),
        ("E4_phis_joint_bal", "joint_bal", e3_ckpt, 1e-3, 5e-5),
        ("E0_st_full_ft", "full_ft", None, 1e-3, 1e-4),
    ]

    results: Dict[str, Dict[str, float]] = {}
    for arm_name, mode, ckpt, lr_h, lr_b in arm_specs:
        t_arm = time.time()
        print(f"\n--- Arm: {arm_name} (mode={mode}) ---", flush=True)
        arm_dir = out_root / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        seed_everything(42)

        if mode in ("frozen", "frozen_lora", "full_ft"):
            m_all: Dict[str, float] = {}
            for task in ("seg", "depth", "normal"):
                seed_everything(42)
                m = train_single_task_head(
                    task=task,
                    stage1_ckpt=ckpt,
                    train_dl=train_dl,
                    test_dl=test_dl,
                    mode=mode,
                    epochs=60,
                    lr_head=lr_h,
                    lr_backbone=lr_b,
                    lora_rank=8,
                    device=device,
                    out_dir=arm_dir,
                )
                m_all.update(m)
        else:
            m_all = train_joint_mtl(
                stage1_ckpt=ckpt,
                train_dl=train_dl,
                test_dl=test_dl,
                balanced=(mode == "joint_bal"),
                epochs=60,
                lr_head=lr_h,
                lr_backbone=lr_b,
                device=device,
                out_dir=arm_dir,
            )

        m_all["elapsed_sec"] = round(time.time() - t_arm, 1)
        results[arm_name] = m_all
        (arm_dir / "metrics.json").write_text(json.dumps(m_all, indent=2), encoding="utf-8")

    # Compute Delta-m vs E0_init_frozen (Stage 1 gain) and vs E0_st_full_ft (retention vs 3x single-task!)
    delta_vs_init = {}
    delta_vs_st = {}
    for arm_name, m in results.items():
        delta_vs_init[arm_name] = compute_delta_m(m, results["E0_init_frozen"], ("seg_miou", "depth_absrel", "norm_mean_deg"))
        delta_vs_st[arm_name] = compute_delta_m(m, results["E0_st_full_ft"], ("seg_miou", "depth_absrel", "norm_mean_deg"))

    print("\n=== [4/4] Zero-Shot CIFAR-10 Eval + Multi-Task Visual Demo Generation ===", flush=True)
    demo_indices = [0, 150, 320, 500]
    demo_imgs_01 = [test_ds[i]["image"] for i in demo_indices]
    zs_cifar10, zs_tags = evaluate_zeroshot_cifar10_and_tags(e2_ckpt, e3_ckpt, phis_path, demo_imgs_01, device=device)

    generate_demo_png(
        test_ds=test_ds,
        demo_indices=demo_indices,
        zs_tags=zs_tags,
        backbone_ckpt=e3_ckpt,
        stage2_dir=out_root / "E3_phis_frozen",
        mode="frozen",
        out_png=str(out_root / "demo_E3_frozen_nyuv2.png"),
        title="E3 (Frozen AM-RADIO + PHI-S ViT-Small, 25M) · 1 Forward Pass -> 4 Capabilities",
        device=device,
    )
    generate_demo_png(
        test_ds=test_ds,
        demo_indices=demo_indices,
        zs_tags=zs_tags,
        backbone_ckpt=e3_ckpt,
        stage2_dir=out_root / "E4_phis_joint_bal",
        mode="joint",
        out_png=str(out_root / "demo_E4_joint_bal_nyuv2.png"),
        title="E4 (AM-RADIO + PHI-S + Balanced Joint FT, 25M) · 1 Forward Pass -> 4 Capabilities",
        device=device,
    )

    master = {
        "total_sec": round(time.time() - t_all, 1),
        "flops_and_params": flops_report,
        "zero_shot_cifar10": zs_cifar10,
        "demo_zs_tags": zs_tags,
        "stage2_test_metrics": results,
        "delta_m_vs_E0_init_frozen": delta_vs_init,
        "delta_m_vs_E0_st_full_ft": delta_vs_st,
    }
    (out_root / "stage2_master_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("\n=== MASTER SUMMARY ===", flush=True)
    print(json.dumps(master, indent=2), flush=True)


if __name__ == "__main__":
    main()
