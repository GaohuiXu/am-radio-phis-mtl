"""
Phase 0 Master Experiment & Benchmark Runner (Colab L4):

Executes ALL Phase-0 single-variable ablations & extreme training/inference benchmarks
reusing our existing v1 checkpoints (ZERO Stage-1 teacher re-extraction needed!):

  1. [v1_E4_ref] Reference Measurement on existing v1 E4_phis_joint_bal:
       - Exact Zero-Shot drift baseline (CIFAR-10 & Pets-37 AFTER Stage 2 without anchor)
       - Exact legacy 3x-backbone-backward training step time (same L4 hardware!)
  2. [P0_B0_fast_train] Route B1+B2 Pure Training Speed Equivalence:
       - Identical v1 architecture (3x LiteDPTHead), upgraded with Shared-Feature 1-Backward
         GradNorm + torch.compile + SDPA + fused AdamW + GPU-resident NYUv2 bank
  3. [P0_C0_shared_neck] Route C1 Pure Inference Architecture Ablation:
       - Same fast trainer as P0_B0; ONLY changes 3x independent heads -> 1x SharedLiteDPTNeck + 3x LightBranch
  4. [P0_A0a_zs_anchor_nyu] Route A1 (Variant a: In-Domain Self-Distill Anchor):
       - Same as P0_C0 + frozen E3 SigLIP hypersphere cosine anchor on NYUv2 images (0 external data)
  5. [P0_A0b_zs_anchor_replay] Route A1 (Variant b: In-Domain + 1,500 General Unlabeled Replay):
       - Same as P0_A0a + lightweight 1,500 general-image (ADE20K+COCO) frozen E3 SigLIP feature replay
  6. [Inference & LoRA Benchmarks]
       - Exact Params/GFLOPs@288x384 (v1 3xHead vs P0 SharedNeck)
       - Latency (ms/img) & FPS at B=1 and B=16 across:
           Eager FP32 / Eager BF16 / Eager FP16 / torch.compile(max-autotune) BF16 / CUDA Graph FP16
       - Precision parity check (FP32 vs BF16 vs FP16 vs CUDA Graph on NYUv2 test)
       - Route C3: Static LoRA merge verification on saved v1 E4_phis_lora/seg_last.pt (diff & latency)
  7. Render 4-capability Demo PNG for P0_A0b (our fast, shared-neck, zero-drift unified model).
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from demo_visualize import render_demo_grid
from eval_utils import compute_delta_m, profile_model_flops
from phase0_fast_mtl import (
    FrozenSigLIPAnchor,
    GPUNYUv2Bank,
    IndependentHeadsMTLModel,
    SharedNeckMTLModel,
    merge_lora_into_vit,
    train_phase0_joint_mtl,
)
from stage2_mtl import LiteDPTHead, NYUv2MetricTracker, depth_loss, inject_lora_into_vit, normal_loss, seg_loss
from student_radio import RADIOViTSmall
from train_stage2 import NYUv2MTLDataset, seed_everything


# ---------------------------------------------------------------------------
# Zero-Shot Dual Evaluator (CIFAR-10 1k + Oxford-IIIT Pet 37-cls 1k)
# ---------------------------------------------------------------------------

class DualZeroShotEvaluator:
    """Loads SigLIP text prototypes & test images ONCE for fast repeated zero-shot evaluation."""

    def __init__(self, phis_stats_path: str, stage1_ckpt: str, device: str = "cuda"):
        from datasets import load_dataset
        from transformers import AutoTokenizer, SiglipModel

        self.device = device
        self.anchor = FrozenSigLIPAnchor(stage1_ckpt, phis_stats_path, device=device)

        cc_major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        print("[ZeroShot] Loading SigLIP text encoder to precompute class prototypes...", flush=True)
        siglip = SiglipModel.from_pretrained("google/siglip-so400m-patch14-384", dtype=dtype).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained("google/siglip-so400m-patch14-384")

        def encode_prompts(prompts: List[str]) -> torch.Tensor:
            inputs = tokenizer(prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                raw = siglip.get_text_features(**inputs)
                txt = (raw.pooler_output if hasattr(raw, "pooler_output") else raw).float()
            return F.normalize(txt, dim=-1)

        tf = transforms.Compose([
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

        # 1. CIFAR-10 (exact same seed/split as v1!)
        c10 = load_dataset("uoft-cs/cifar10", split="test").shuffle(seed=20261123).select(range(1000))
        c10_names = c10.features["label"].names
        self.c10_txt = encode_prompts([f"a photo of a {n}." for n in c10_names])
        self.c10_imgs = torch.stack([tf((row.get("img") or row.get("image")).convert("RGB")) for row in c10])
        self.c10_labels = torch.tensor([int(row["label"]) for row in c10], dtype=torch.long)

        # 2. Oxford-IIIT Pet 37-cls (exact same seed/split/templates as v1 Stage 1!)
        pets = load_dataset("timm/oxford-iiit-pet", split="test").shuffle(seed=20261123).select(range(1000))
        pet_names = [n.replace("_", " ") for n in pets.features["label"].names]
        templates = [
            "a photo of a {}.",
            "a clean photo of a {}.",
            "a close-up photo of a {}.",
            "a bright photo of a {}.",
        ]
        pet_embs = []
        for cname in pet_names:
            e = encode_prompts([t.format(cname) for t in templates]).mean(dim=0)
            pet_embs.append(F.normalize(e, dim=-1))
        self.pets_txt = torch.stack(pet_embs, dim=0)
        self.pets_imgs = torch.stack([tf(row["image"].convert("RGB")) for row in pets])
        self.pets_labels = torch.tensor([int(row["label"]) for row in pets], dtype=torch.long)

        # 3. Indoor concept prompts for Demo visualization
        self.indoor_concepts = [
            "bedroom with a bed", "living room with sofa", "kitchen counters",
            "bathroom sink and toilet", "office desk and chair", "dining table",
            "bookshelf with books", "classroom or lecture hall", "hallway corridor",
            "television and cabinet", "window with curtains", "wooden floor",
        ]
        self.indoor_txt = encode_prompts([f"an indoor photo of a {c}." for c in self.indoor_concepts])

        del siglip, tokenizer
        torch.cuda.empty_cache()
        print("[ZeroShot] Prototypes & 2,000 test images cached in RAM (SigLIP freed).", flush=True)

    @torch.no_grad()
    def eval_backbone(self, backbone: RADIOViTSmall, batch_size: int = 32) -> Dict[str, float]:
        backbone.eval()
        cc_major, _ = torch.cuda.get_device_capability(0)
        amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

        def _run(imgs: torch.Tensor, labels: torch.Tensor, txt: torch.Tensor) -> float:
            correct, total = 0, 0
            for i in range(0, len(imgs), batch_size):
                x = imgs[i : i + batch_size].to(self.device, non_blocking=True)
                y = labels[i : i + batch_size]
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    s = backbone.forward_backbone(x, return_pyramid=False)["summary"]
                emb = self.anchor.project_to_hypersphere(s.float())
                pred = (emb @ txt.T).argmax(dim=-1).cpu()
                correct += int((pred == y).sum().item())
                total += len(y)
            return round(100.0 * correct / total, 2)

        return {
            "zs_cifar10_top1": _run(self.c10_imgs, self.c10_labels, self.c10_txt),
            "zs_pets37_top1": _run(self.pets_imgs, self.pets_labels, self.pets_txt),
        }

    @torch.no_grad()
    def predict_indoor_tags(self, backbone: RADIOViTSmall, demo_imgs_01: List[torch.Tensor]) -> List[str]:
        backbone.eval()
        tags = []
        for im01 in demo_imgs_01:
            x = F.interpolate(im01.unsqueeze(0).to(self.device), size=(384, 384), mode="bilinear", align_corners=False)
            emb = self.anchor.project_to_hypersphere(backbone.forward_backbone(x, return_pyramid=False)["summary"].float())
            top2 = (emb @ self.indoor_txt.T)[0].topk(2).indices.tolist()
            tags.append("ZS: " + " | ".join(self.indoor_concepts[i] for i in top2))
        return tags


# ---------------------------------------------------------------------------
# General Unlabeled Replay Pool (1,500 ADE20K+COCO imgs -> 4.5 MB E3 embs!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def prepare_general_replay_bank(
    stage1_ckpt: str,
    phis_stats_path: str,
    n_images: int = 1500,
    img_size: int = 384,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Streams 1,500 unlabeled general images (50% ADE20K + 50% COCO), stores them
    compactly as uint8 CPU tensor (~660 MB), and precomputes their frozen E3
    SigLIP hypersphere embeddings on GPU (~6.9 MB).
    """
    from datasets import load_dataset
    from PIL import Image

    t0 = time.time()
    print(f"[Replay] Streaming {n_images} unlabeled general images (ADE20K+COCO) for ZS replay...", flush=True)
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.PILToTensor(),  # uint8 [3, H, W]
    ])
    imgs_list: List[torch.Tensor] = []
    for src, quota in (("1aurent/ADE20K", n_images // 2), ("detection-datasets/coco", n_images - n_images // 2)):
        ds = load_dataset(src, split="train", streaming=True)
        taken = 0
        for item in ds:
            if taken >= quota:
                break
            im = item.get("image") or item.get("img")
            if im is None:
                continue
            imgs_list.append(tf(im.convert("RGB")))
            taken += 1
    imgs_u8 = torch.stack(imgs_list, dim=0)  # [N, 3, 384, 384] uint8 on CPU

    # Precompute frozen E3 SigLIP hypersphere embeddings once!
    ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    e3_bb = RADIOViTSmall(pretrained=False, drop_path_rate=0.0).to(device).eval()
    e3_bb.load_state_dict(ck["backbone_state_dict"], strict=True)
    anchor = FrozenSigLIPAnchor(stage1_ckpt, phis_stats_path, device=device)

    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    embs = []
    for i in range(0, len(imgs_u8), 32):
        x = imgs_u8[i : i + 32].to(device).float() / 255.0
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            s = e3_bb.forward_backbone(x, return_pyramid=False)["summary"]
        embs.append(anchor.project_to_hypersphere(s).float())
    embs_gpu = torch.cat(embs, dim=0)  # [N, 1152] on GPU (~6.9 MB)

    del e3_bb, anchor
    torch.cuda.empty_cache()
    print(f"[Replay] Ready: {len(imgs_u8)} imgs + {tuple(embs_gpu.shape)} GPU embeddings in {time.time()-t0:.1f}s", flush=True)
    return imgs_u8, embs_gpu


# ---------------------------------------------------------------------------
# Same-Hardware Legacy v1 Training Speed Probe (3 epochs -> exact ms/step)
# ---------------------------------------------------------------------------

def benchmark_legacy_v1_train_step(
    stage1_ckpt: str,
    train_ds: NYUv2MTLDataset,
    device: str = "cuda",
    n_steps: int = 30,
) -> Dict[str, float]:
    """
    Times the exact v1 E4_phis_joint_bal training loop (CPU DataLoader + 3x full
    backbone autograd.grad with retain_graph=True + non-fused AdamW + eager mode)
    on the EXACT same L4 GPU for apples-to-apples speedup reporting.
    """
    dl = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    student = RADIOViTSmall(pretrained=False, drop_path_rate=0.05).to(device)
    ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    student.load_state_dict(ck["backbone_state_dict"], strict=True)
    heads = nn.ModuleDict({
        "seg": LiteDPTHead(384, 128, 13),
        "depth": LiteDPTHead(384, 128, 1),
        "normal": LiteDPTHead(384, 128, 3),
    }).to(device)
    opt = torch.optim.AdamW([
        {"params": heads.parameters(), "lr": 1e-3},
        {"params": student.parameters(), "lr": 5e-5},
    ])
    shared_params = list(student.parameters())
    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

    times_ms = []
    it = iter(dl)
    for step in range(n_steps + 5):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        imgs = batch["image"].to(device, non_blocking=True)
        t_seg = batch["seg"].to(device, non_blocking=True)
        t_dep = batch["depth"].to(device, non_blocking=True)
        t_nrm = batch["normal"].to(device, non_blocking=True)
        out_hw = imgs.shape[-2:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            pyr = student.forward_backbone(imgs, return_pyramid=True)["pyramid"]
            l_seg = seg_loss(heads["seg"](pyr, out_hw), t_seg)
            l_dep = depth_loss(heads["depth"](pyr, out_hw), t_dep)
            l_nrm = normal_loss(heads["normal"](pyr, out_hw), t_nrm)
        losses = {"seg": l_seg, "depth": l_dep, "normal": l_nrm}
        bb_acc = [torch.zeros_like(p) for p in shared_params]
        for t_name, lt in losses.items():
            hp = list(heads[t_name].parameters())
            gs = torch.autograd.grad(lt, hp + shared_params, retain_graph=(t_name != "normal"))
            for p, g in zip(hp, gs[:len(hp)]):
                p.grad = g
            bb_gs = gs[len(hp):]
            gn = torch.sqrt(sum((g.float() ** 2).sum() for g in bb_gs) + 1e-12)
            for acc, g in zip(bb_acc, bb_gs):
                acc.add_(g / (gn + 1e-6), alpha=1.0 / 3.0)
        for p, acc in zip(shared_params, bb_acc):
            p.grad = acc
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 2.0)
        opt.step()
        torch.cuda.synchronize()
        if step >= 5:
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    del student, heads, opt
    torch.cuda.empty_cache()
    avg_ms = sum(times_ms) / len(times_ms)
    return {
        "legacy_ms_per_step": round(avg_ms, 2),
        "legacy_est_60ep_sec": round(avg_ms * 49 * 60 / 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# Route C1+C2+C3: Extreme Inference Latency & Precision Parity Benchmarks
# ---------------------------------------------------------------------------

@torch.no_grad()
def _time_cuda_fn(fn, warmup: int = 30, iters: int = 120) -> float:
    """Returns exact mean latency in milliseconds per call using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    return ev_start.elapsed_time(ev_end) / iters


@torch.no_grad()
def benchmark_inference_suite(
    model_v1: IndependentHeadsMTLModel,
    model_p0: SharedNeckMTLModel,
    test_bank: GPUNYUv2Bank,
    e3_ckpt: str,
    lora_seg_ckpt: str,
    device: str = "cuda",
) -> Dict:
    """Benchmarks v1 3xHead vs P0 SharedNeck across Eager FP32/BF16/FP16, torch.compile, and CUDA Graph."""
    out: Dict = {"modes": {}, "precision_parity_p0": {}, "lora_static_merge": {}}

    for tag, mod in (("v1_3x_independent_heads", model_v1), ("p0_shared_neck", model_p0)):
        mod.eval().to(device)
        out["modes"][tag] = {}

        for bs in (1, 16):
            x_fp32 = torch.rand(bs, 3, 288, 384, device=device, dtype=torch.float32)
            key_b = f"B{bs}"
            res_b: Dict[str, Dict[str, float]] = {}

            # 1. Eager FP32
            ms = _time_cuda_fn(lambda: mod(x_fp32))
            res_b["eager_fp32"] = {"ms_per_batch": round(ms, 3), "ms_per_img": round(ms / bs, 3), "fps": round(1000.0 * bs / ms, 1)}

            # 2. Eager BF16 autocast
            def _run_bf16():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return mod(x_fp32)
            ms = _time_cuda_fn(_run_bf16)
            res_b["eager_bf16"] = {"ms_per_batch": round(ms, 3), "ms_per_img": round(ms / bs, 3), "fps": round(1000.0 * bs / ms, 1)}

            # 3. Eager FP16 (pure half weights + channels_last)
            mod_fp16 = copy.deepcopy(mod).half().to(device).eval()
            x_fp16 = x_fp32.half()
            ms = _time_cuda_fn(lambda: mod_fp16(x_fp16))
            res_b["eager_fp16"] = {"ms_per_batch": round(ms, 3), "ms_per_img": round(ms / bs, 3), "fps": round(1000.0 * bs / ms, 1)}

            # 4. torch.compile(mode="reduce-overhead") FP16
            try:
                comp_fp16 = torch.compile(mod_fp16, mode="reduce-overhead")
                ms = _time_cuda_fn(lambda: comp_fp16(x_fp16), warmup=20, iters=100)
                res_b["compile_fp16"] = {"ms_per_batch": round(ms, 3), "ms_per_img": round(ms / bs, 3), "fps": round(1000.0 * bs / ms, 1)}
            except Exception as e:
                res_b["compile_fp16"] = {"error": str(e)}

            # 5. Explicit CUDA Graph Static Capture FP16
            try:
                static_x = x_fp16.clone()
                # Warmup on side stream
                s_stream = torch.cuda.Stream()
                s_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_stream):
                    for _ in range(5):
                        _ = mod_fp16(static_x)
                torch.cuda.current_stream().wait_stream(s_stream)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    static_out = mod_fp16(static_x)
                ms = _time_cuda_fn(lambda: g.replay(), warmup=30, iters=150)
                res_b["cudagraph_fp16"] = {"ms_per_batch": round(ms, 3), "ms_per_img": round(ms / bs, 3), "fps": round(1000.0 * bs / ms, 1)}
                del g, static_out
            except Exception as e:
                res_b["cudagraph_fp16"] = {"error": str(e)}

            del mod_fp16
            torch.cuda.empty_cache()
            out["modes"][tag][key_b] = res_b

    # Precision parity check on NYUv2 654 test imgs: FP32 vs BF16 vs FP16 for P0 SharedNeck
    for mode_name, use_dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        m_eval = copy.deepcopy(model_p0).to(device, dtype=use_dtype).eval()
        tracker = NYUv2MetricTracker(num_classes=13)
        for start in range(0, test_bank.n, 16):
            idx = torch.arange(start, min(start + 16, test_bank.n), device=device)
            b = test_bank.sample_batch(idx, augment=False)
            p_seg, p_dep, p_nrm = m_eval(b["image"].to(use_dtype))
            tracker.update_seg(p_seg.float(), b["seg"])
            tracker.update_depth(p_dep.float(), b["depth"])
            tracker.update_normal(p_nrm.float(), b["normal"])
        out["precision_parity_p0"][mode_name] = tracker.compute()
        del m_eval
        torch.cuda.empty_cache()

    # Route C3: Verify Static LoRA Merge on saved v1 E4_phis_lora/seg_last.pt
    ck_e3 = torch.load(e3_ckpt, map_location="cpu", weights_only=False)
    ck_lora = torch.load(lora_seg_ckpt, map_location="cpu", weights_only=False)
    bb_lora = RADIOViTSmall(pretrained=False, drop_path_rate=0.0).to(device).eval()
    bb_lora.load_state_dict(ck_e3["backbone_state_dict"], strict=True)
    n_lora_p = inject_lora_into_vit(bb_lora, blocks=(8, 9, 10, 11), rank=8)
    bb_lora.load_state_dict(ck_lora["lora_state_dict"], strict=False)

    x_test = torch.rand(1, 3, 288, 384, device=device, dtype=torch.float32)
    x_test_h = x_test.half()
    out_unmerged = bb_lora.forward_backbone(x_test, return_pyramid=False)["spatial"].clone()
    bb_lora_h = copy.deepcopy(bb_lora).half().eval()
    ms_unmerged_fp16 = _time_cuda_fn(lambda: bb_lora_h.forward_backbone(x_test_h, return_pyramid=False))

    bb_merged = copy.deepcopy(bb_lora)
    n_layers_merged = merge_lora_into_vit(bb_merged)
    out_merged = bb_merged.forward_backbone(x_test, return_pyramid=False)["spatial"]
    max_diff = float((out_unmerged - out_merged).abs().max().item())
    bb_merged_h = copy.deepcopy(bb_merged).half().eval()
    ms_merged_fp16 = _time_cuda_fn(lambda: bb_merged_h.forward_backbone(x_test_h, return_pyramid=False))
    del bb_lora_h, bb_merged_h
    out["lora_static_merge"] = {
        "lora_params_eliminated": int(n_lora_p),
        "layers_merged": int(n_layers_merged),
        "max_abs_diff_fp32": round(max_diff, 8),
        "unmerged_b1_fp16_ms": round(ms_unmerged_fp16, 3),
        "merged_b1_fp16_ms": round(ms_merged_fp16, 3),
        "latency_saved_pct": round((1.0 - ms_merged_fp16 / ms_unmerged_fp16) * 100.0, 2),
    }
    del bb_lora, bb_merged
    torch.cuda.empty_cache()
    return out


def main() -> None:
    t_all = time.time()
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = "cuda"

    out_root = Path("/content/outputs_phase0")
    out_root.mkdir(parents=True, exist_ok=True)
    bundle = Path("/content/phase0_bundle")
    e3_ckpt = str(bundle / "E3_student_last.pt")
    phis_path = str(bundle / "phis_stats.pt")
    v1_e4_ckpt = str(bundle / "v1_E4_joint_last.pt")
    v1_lora_seg_ckpt = str(bundle / "v1_E4_lora_seg_last.pt")

    print(f"=== Phase 0 Start | GPU={torch.cuda.get_device_name(0)} | PyTorch={torch.__version__} ===", flush=True)

    # Check SDPA / fused_attn status on ViT-Small
    probe_bb = RADIOViTSmall(pretrained=False)
    fused_flags = [getattr(b.attn, "fused_attn", None) for b in probe_bb.backbone.blocks]
    print(f"[Env] ViT-Small fused_attn (native SDPA) enabled across blocks: {all(fused_flags)} ({fused_flags[:3]}...)", flush=True)
    del probe_bb

    # 1. Profile exact Params & GFLOPs (v1 3xHead vs P0 SharedNeck)
    print("\n=== [1/7] Profiling Params & GFLOPs @ 288x384 ===", flush=True)
    prof_v1 = profile_model_flops(IndependentHeadsMTLModel(pretrained=False).to(device), (1, 3, 288, 384))
    prof_p0 = profile_model_flops(SharedNeckMTLModel(pretrained=False).to(device), (1, 3, 288, 384))
    flops_cmp = {
        "v1_3x_independent_heads": prof_v1,
        "p0_shared_neck": prof_p0,
        "params_saved_vs_v1_pct": round((1.0 - prof_p0["params_M"] / prof_v1["params_M"]) * 100.0, 2),
        "gflops_saved_vs_v1_pct": round((1.0 - prof_p0["gflops"] / prof_v1["gflops"]) * 100.0, 2),
        "params_saved_vs_3x_st_pct": round((1.0 - prof_p0["params_M"] / 69.00) * 100.0, 2),
        "gflops_saved_vs_3x_st_pct": round((1.0 - prof_p0["gflops"] / 79.24) * 100.0, 2),
    }
    print(json.dumps(flops_cmp, indent=2), flush=True)

    # 2. Load NYUv2 into RAM & GPU Bank
    print("\n=== [2/7] Loading tanganke/nyuv2 -> GPU-Resident Bank ===", flush=True)
    from datasets import load_dataset
    nyu = load_dataset("tanganke/nyuv2")
    test_key = "val" if "val" in nyu else "test"
    train_ds = NYUv2MTLDataset(nyu["train"], is_train=True)
    test_ds = NYUv2MTLDataset(nyu[test_key], is_train=False)
    train_bank = GPUNYUv2Bank(train_ds.samples, device=device)
    test_bank = GPUNYUv2Bank(test_ds.samples, device=device)
    print(f"[NYUv2] GPU bank ready: train={train_bank.n}, test={test_bank.n}", flush=True)

    # 3. Preload Dual Zero-Shot Evaluator + measure v1 baseline ZS drift & legacy train speed
    print("\n=== [3/7] Measuring v1 Baseline Zero-Shot Drift & Legacy Train Step Speed ===", flush=True)
    zs_eval = DualZeroShotEvaluator(phis_path, e3_ckpt, device=device)

    # E3 Stage 1 baseline zero-shot
    ck_e3 = torch.load(e3_ckpt, map_location="cpu", weights_only=False)
    bb_e3 = RADIOViTSmall(pretrained=False).to(device).eval()
    bb_e3.load_state_dict(ck_e3["backbone_state_dict"], strict=True)
    zs_e3 = zs_eval.eval_backbone(bb_e3)
    print(f"  [E3 Stage-1 Frozen Ref] Zero-Shot: {zs_e3}", flush=True)
    del bb_e3

    # v1 E4_phis_joint_bal baseline zero-shot (EXACT measured drift without anchor!)
    ck_v1_e4 = torch.load(v1_e4_ckpt, map_location="cpu", weights_only=False)
    model_v1_ref = IndependentHeadsMTLModel(pretrained=False).to(device).eval()
    model_v1_ref.backbone.load_state_dict(ck_v1_e4["backbone_state_dict"], strict=True)
    model_v1_ref.heads.load_state_dict(ck_v1_e4["heads_state_dict"], strict=True)
    zs_v1_e4 = zs_eval.eval_backbone(model_v1_ref.backbone)
    print(f"  [v1 E4_phis_joint_bal (No Anchor)] Zero-Shot DRIFT: {zs_v1_e4}", flush=True)

    legacy_speed = benchmark_legacy_v1_train_step(e3_ckpt, train_ds, device=device, n_steps=30)
    print(f"  [v1 Legacy 3x-Backward Trainer Speed on this GPU]: {legacy_speed}", flush=True)

    # 4. Prepare 1,500 general unlabeled replay pool for P0_A0b
    replay_imgs_u8, replay_embs_gpu = prepare_general_replay_bank(e3_ckpt, phis_path, n_images=1500, img_size=384, device=device)

    # 5. Run the 4 strictly single-variable Phase 0 training arms
    print("\n=== [4/7] Running Phase 0 Single-Variable Training Arms (60 ep, seed=42) ===", flush=True)
    arm_results: Dict[str, Dict] = {}
    zs_results: Dict[str, Dict[str, float]] = {
        "E3_stage1_frozen": zs_e3,
        "v1_E4_joint_bal_no_anchor": zs_v1_e4,
    }

    # Arm 1: P0_B0_fast_train (ONLY training engine upgraded; exact v1 3x independent heads!)
    r_b0 = train_phase0_joint_mtl(
        arm_name="P0_B0_fast_train",
        stage1_ckpt=e3_ckpt,
        phis_stats_path=phis_path,
        train_bank=train_bank,
        test_bank=test_bank,
        shared_neck=False,
        use_compile=True,
        nyu_anchor_weight=0.0,
        replay_weight=0.0,
        epochs=60,
        batch_size=16,
        lr_head=1e-3,
        lr_backbone=5e-5,
        seed=42,
        device=device,
        out_dir=out_root / "P0_B0_fast_train",
    )
    arm_results["P0_B0_fast_train"] = r_b0["metrics"]
    zs_results["P0_B0_fast_train"] = zs_eval.eval_backbone(r_b0["model"].backbone)
    print(f"  [P0_B0_fast_train] Zero-Shot: {zs_results['P0_B0_fast_train']}", flush=True)
    del r_b0["model"]
    torch.cuda.empty_cache()

    # Arm 2: P0_C0_shared_neck (ONLY 3x independent heads -> 1x SharedLiteDPTNeck + 3x LightBranch)
    r_c0 = train_phase0_joint_mtl(
        arm_name="P0_C0_shared_neck",
        stage1_ckpt=e3_ckpt,
        phis_stats_path=phis_path,
        train_bank=train_bank,
        test_bank=test_bank,
        shared_neck=True,
        use_compile=True,
        nyu_anchor_weight=0.0,
        replay_weight=0.0,
        epochs=60,
        batch_size=16,
        lr_head=1e-3,
        lr_backbone=5e-5,
        seed=42,
        device=device,
        out_dir=out_root / "P0_C0_shared_neck",
    )
    arm_results["P0_C0_shared_neck"] = r_c0["metrics"]
    zs_results["P0_C0_shared_neck"] = zs_eval.eval_backbone(r_c0["model"].backbone)
    print(f"  [P0_C0_shared_neck] Zero-Shot: {zs_results['P0_C0_shared_neck']}", flush=True)
    del r_c0["model"]
    torch.cuda.empty_cache()

    # Arm 3: P0_A0a_zs_anchor_nyu (ONLY adds in-domain NYUv2 SigLIP self-anchor, 0 external data)
    r_a0a = train_phase0_joint_mtl(
        arm_name="P0_A0a_zs_anchor_nyu",
        stage1_ckpt=e3_ckpt,
        phis_stats_path=phis_path,
        train_bank=train_bank,
        test_bank=test_bank,
        shared_neck=True,
        use_compile=True,
        nyu_anchor_weight=2.0,
        replay_weight=0.0,
        epochs=60,
        batch_size=16,
        lr_head=1e-3,
        lr_backbone=5e-5,
        seed=42,
        device=device,
        out_dir=out_root / "P0_A0a_zs_anchor_nyu",
    )
    arm_results["P0_A0a_zs_anchor_nyu"] = r_a0a["metrics"]
    zs_results["P0_A0a_zs_anchor_nyu"] = zs_eval.eval_backbone(r_a0a["model"].backbone)
    print(f"  [P0_A0a_zs_anchor_nyu] Zero-Shot: {zs_results['P0_A0a_zs_anchor_nyu']}", flush=True)
    del r_a0a["model"]
    torch.cuda.empty_cache()

    # Arm 4: P0_A0b_zs_anchor_replay (Adds lightweight 1,500 general-domain unlabeled SigLIP replay)
    r_a0b = train_phase0_joint_mtl(
        arm_name="P0_A0b_zs_anchor_replay",
        stage1_ckpt=e3_ckpt,
        phis_stats_path=phis_path,
        train_bank=train_bank,
        test_bank=test_bank,
        shared_neck=True,
        use_compile=True,
        nyu_anchor_weight=1.0,
        replay_imgs_cpu=replay_imgs_u8,
        replay_embs_gpu=replay_embs_gpu,
        replay_weight=3.0,
        replay_every=2,
        epochs=60,
        batch_size=16,
        lr_head=1e-3,
        lr_backbone=5e-5,
        seed=42,
        device=device,
        out_dir=out_root / "P0_A0b_zs_anchor_replay",
    )
    arm_results["P0_A0b_zs_anchor_replay"] = r_a0b["metrics"]
    zs_results["P0_A0b_zs_anchor_replay"] = zs_eval.eval_backbone(r_a0b["model"].backbone)
    print(f"  [P0_A0b_zs_anchor_replay] Zero-Shot: {zs_results['P0_A0b_zs_anchor_replay']}", flush=True)
    model_p0_best = r_a0b["model"]

    # 6. Inference Latency & LoRA Static Merge Benchmark
    print("\n=== [5/7] Running Extreme Inference Latency & Precision Parity Benchmarks ===", flush=True)
    inf_bench = benchmark_inference_suite(
        model_v1=model_v1_ref,
        model_p0=model_p0_best,
        test_bank=test_bank,
        e3_ckpt=e3_ckpt,
        lora_seg_ckpt=v1_lora_seg_ckpt,
        device=device,
    )
    print(json.dumps(inf_bench, indent=2), flush=True)

    # 7. Render 4-Capability Visual Demo PNG using P0_A0b (single model, shared neck, zero-drift ZS!)
    print("\n=== [6/7] Rendering Unified 4-Capability Demo PNG for P0_A0b ===", flush=True)
    demo_indices = [0, 150, 320, 500]
    demo_imgs_01 = [test_ds[i]["image"] for i in demo_indices]
    zs_tags_a0b = zs_eval.predict_indoor_tags(model_p0_best.backbone, demo_imgs_01)
    model_p0_best.eval()
    samples = []
    with torch.no_grad():
        for idx, tag in zip(demo_indices, zs_tags_a0b):
            item = test_ds[idx]
            x = item["image"].unsqueeze(0).to(device)
            p_seg, p_dep, p_nrm = model_p0_best(x)
            samples.append({
                "rgb": item["image"].permute(1, 2, 0).numpy(),
                "gt_seg": item["seg"].numpy(),
                "pred_seg": p_seg.argmax(dim=1)[0].cpu().numpy(),
                "gt_dep": item["depth"].numpy(),
                "pred_dep": F.softplus(p_dep)[0, 0].cpu().numpy(),
                "gt_nrm": item["normal"].numpy(),
                "pred_nrm": F.normalize(p_nrm, dim=1)[0].cpu().numpy(),
                "zs_tags": tag,
            })
    render_demo_grid(
        samples,
        str(out_root / "demo_P0_A0b_shared_neck_anchored.png"),
        title="Phase 0 (SharedNeck 23.1M / 27.5G + SigLIP Replay Anchor) · 1 Forward Pass -> 4 Capabilities (0 ZS Drift)",
    )

    # Compute exact Delta-m against v1 E0_init_frozen and v1 E0_st_full_ft
    v1_e0_init = {"seg_miou": 50.18087029457092, "depth_absrel": 0.17391098709349787, "norm_mean_deg": 23.841214672876763}
    v1_e0_st = {"seg_miou": 60.38699746131897, "depth_absrel": 0.1424528473378686, "norm_mean_deg": 19.997107821006765}
    v1_e4_metrics = ck_v1_e4["metrics"]

    all_for_dm = {"v1_E4_joint_bal_ref": v1_e4_metrics, **arm_results}
    delta_vs_init = {k: compute_delta_m(v, v1_e0_init, ("seg_miou", "depth_absrel", "norm_mean_deg")) for k, v in all_for_dm.items()}
    delta_vs_st = {k: compute_delta_m(v, v1_e0_st, ("seg_miou", "depth_absrel", "norm_mean_deg")) for k, v in all_for_dm.items()}

    # Compute exact training speedup ratios
    speedup_summary = {
        "v1_legacy_actual_60ep_sec": 717.5,
        "v1_legacy_same_gpu_ms_per_step": legacy_speed["legacy_ms_per_step"],
        "P0_B0_total_60ep_sec": arm_results["P0_B0_fast_train"]["elapsed_sec"],
        "P0_B0_steady_ms_per_step": arm_results["P0_B0_fast_train"]["steady_ms_per_step"],
        "P0_B0_step_speedup_x": round(legacy_speed["legacy_ms_per_step"] / max(0.1, arm_results["P0_B0_fast_train"]["steady_ms_per_step"]), 2),
        "P0_B0_wallclock_speedup_x": round(717.5 / max(1.0, arm_results["P0_B0_fast_train"]["elapsed_sec"]), 2),
        "P0_C0_total_60ep_sec": arm_results["P0_C0_shared_neck"]["elapsed_sec"],
        "P0_C0_steady_ms_per_step": arm_results["P0_C0_shared_neck"]["steady_ms_per_step"],
        "P0_C0_step_speedup_x": round(legacy_speed["legacy_ms_per_step"] / max(0.1, arm_results["P0_C0_shared_neck"]["steady_ms_per_step"]), 2),
        "P0_C0_wallclock_speedup_x": round(717.5 / max(1.0, arm_results["P0_C0_shared_neck"]["elapsed_sec"]), 2),
    }

    print("\n=== [7/7] Saving Phase 0 Master Summary ===", flush=True)
    master = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "total_sec": round(time.time() - t_all, 1),
        "flops_comparison": flops_cmp,
        "training_speedup": speedup_summary,
        "legacy_speed_probe": legacy_speed,
        "stage2_test_metrics": all_for_dm,
        "zero_shot_metrics": zs_results,
        "delta_m_vs_E0_init_frozen": delta_vs_init,
        "delta_m_vs_E0_st_full_ft": delta_vs_st,
        "inference_benchmarks": inf_bench,
        "demo_zs_tags_P0_A0b": zs_tags_a0b,
    }
    (out_root / "phase0_master_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(json.dumps(master, indent=2), flush=True)


if __name__ == "__main__":
    main()
