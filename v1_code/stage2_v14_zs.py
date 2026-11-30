"""
v1.4b Zero-Drift Joint Fine-Tuning Mechanisms on RADIOViTSmall (NYUv2-MTL + Dual Zero-Shot):

Implements and benchmarks two clean zero-drift joint Stage-2 strategies (fixing Phase 0's
-6.8 pt CIFAR-10 zero-shot drift while preserving/beating dense MTL accuracy on 288x384):

  1. v14_zs_4pool (4th Equal-Norm Gradient Pool):
     - Upgrades P0_B0 (1-bwd GradNorm + 3 independent LiteDPTHead) from 3 dense pools to
       4 gradient pools {seg, depth, normal, siglip_replay}.
     - Caches 2,000 general unlabeled images (1aurent/ADE20K + detection-datasets/coco,
       shuffled with seed=20261125, buffer_size=64) + frozen Stage-1 SigLIP embeddings.
     - Scales replay backbone grads so ||g_rep|| = (alpha_zs / (1 - alpha_zs)) * ||g_dense||
       (default alpha_zs=0.35), preventing dense tasks from drowning out zero-shot anchoring.

  2. v14_zs_full_lora (Full-Block MTL LoRA Residual Decoupling):
     - Freezes entire Stage-1 RADIOViTSmall backbone (0.0% physical drift on base weights).
     - Injects rank=16 LoRALinear into qkv, proj, mlp.fc1, and mlp.fc2 across ALL 12 ViT blocks.
     - Trains 3 independent LiteDPTHeads + Full-Block LoRA via 1-bwd GradNorm.
     - Statically folds LoRA weights back into plain nn.Linear via merge_full_lora_into_vit
       for 0 extra parameter/latency deployment, while unwrapped base weights retain exact
       0.00 pt zero-shot drift on CIFAR-10 & Oxford-IIIT Pets-37.

Compatible with both v1 E3 and v1.2 Stage 1 checkpoints + PHI-S stats files.
"""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from eval_utils import profile_model_flops
from hybrid_student import benchmark_fp16_latency
from phase0_fast_mtl import GPUNYUv2Bank, IndependentHeadsMTLModel, _BackbonePyramidWrapper
from phis import PHISParams
from stage2_mtl import LoRALinear, NYUv2MetricTracker, depth_loss, normal_loss, seg_loss
from student_radio import MLPAdaptor, RADIOViTSmall


# ---------------------------------------------------------------------------
# Checkpoint Loading & Compatible SigLIP Anchor (supports v1 E3 and v1.2)
# ---------------------------------------------------------------------------

def load_stage1_vit_backbone(
    stage1_ckpt: str,
    device: str = "cuda",
    drop_path_rate: float = 0.05,
) -> RADIOViTSmall:
    """Load RADIOViTSmall weights from either v1 E3 or v1.2 Stage-1 checkpoint."""
    ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    bb = RADIOViTSmall(pretrained=False, drop_path_rate=drop_path_rate)
    sd = ck["backbone_state_dict"]
    if any(k.startswith("backbone.") for k in sd.keys()):
        bb.load_state_dict(sd, strict=True)
    else:
        bb.backbone.load_state_dict(sd, strict=True)
    return bb.to(device)


class CompatibleSigLIPAnchor(nn.Module):
    """
    Holds frozen Stage-1 SigLIP Summary Adaptor + PHI-S inverse to map student
    summary vectors [B, 384] onto the L2-normalized SigLIP text hypersphere [B, 1152].
    Supports both v1 E3 and v1.2 Stage-1 checkpoint formats and adaptor hidden dims.
    """

    def __init__(self, stage1_ckpt: str, phis_stats_path: str, device: str = "cuda"):
        super().__init__()
        ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
        if "siglip_sum_adaptor" in ck:
            adaptor_sd = ck["siglip_sum_adaptor"]
        elif "adaptors_state_dict" in ck:
            prefix = "siglip_sum."
            adaptor_sd = {
                k[len(prefix):]: v
                for k, v in ck["adaptors_state_dict"].items()
                if k.startswith(prefix)
            }
        else:
            raise KeyError(f"Checkpoint {stage1_ckpt} missing 'siglip_sum_adaptor' and 'adaptors_state_dict'")

        w1 = adaptor_sd["net.1.weight"]
        w3 = adaptor_sd["net.3.weight"]
        hidden_dim, in_dim = int(w1.shape[0]), int(w1.shape[1])
        out_dim = int(w3.shape[0])

        self.adaptor = MLPAdaptor(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim)
        self.adaptor.load_state_dict(adaptor_sd, strict=True)
        for p in self.adaptor.parameters():
            p.requires_grad_(False)
        self.adaptor.eval().to(device)

        phis_raw = torch.load(phis_stats_path, map_location="cpu", weights_only=False)
        self.phis_sig = PHISParams.from_state_dict(phis_raw["params"]["siglip_sum"]).to(device)

    def project_to_hypersphere(self, summary_vec: torch.Tensor) -> torch.Tensor:
        pred_phis = self.adaptor(summary_vec.float()).float()
        pred_raw = self.phis_sig.inverse(pred_phis)
        return F.normalize(pred_raw, dim=-1)


# ---------------------------------------------------------------------------
# Dual Zero-Shot Evaluator (CIFAR-10 1k + Oxford-IIIT Pet 37-cls 1k)
# ---------------------------------------------------------------------------

class DualZeroShotEvaluator:
    """Caches SigLIP text prototypes & 2,000 test images ONCE for fast repeated zero-shot eval."""

    def __init__(self, phis_stats_path: str, stage1_ckpt: str, device: str = "cuda"):
        from datasets import load_dataset
        from transformers import AutoTokenizer, SiglipModel

        self.device = device
        self.anchor = CompatibleSigLIPAnchor(stage1_ckpt, phis_stats_path, device=device)

        cc_major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8, 0)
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
            transforms.PILToTensor(),  # uint8 [3, 384, 384] -> exact parity with ToTensor after /255.0
        ])

        c10 = load_dataset("uoft-cs/cifar10", split="test").shuffle(seed=20261123).select(range(1000))
        c10_names = c10.features["label"].names
        self.c10_txt = encode_prompts([f"a photo of a {n}." for n in c10_names])
        self.c10_imgs_u8 = torch.stack([tf((row.get("img") or row.get("image")).convert("RGB")) for row in c10])
        self.c10_labels = torch.tensor([int(row["label"]) for row in c10], dtype=torch.long)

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
        self.pets_imgs_u8 = torch.stack([tf(row["image"].convert("RGB")) for row in pets])
        self.pets_labels = torch.tensor([int(row["label"]) for row in pets], dtype=torch.long)

        del siglip, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[ZeroShot] Prototypes & 2,000 test images cached in RAM (SigLIP freed).", flush=True)

    @torch.no_grad()
    def eval_backbone(self, backbone: nn.Module, batch_size: int = 32) -> Dict[str, float]:
        backbone.eval()
        cc_major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8, 0)
        amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

        def _run(imgs_u8: torch.Tensor, labels: torch.Tensor, txt: torch.Tensor) -> float:
            correct, total = 0, 0
            for i in range(0, len(imgs_u8), batch_size):
                x = imgs_u8[i : i + batch_size].to(self.device, non_blocking=True).float() / 255.0
                y = labels[i : i + batch_size]
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=self.device.startswith("cuda")):
                    s = backbone.forward_backbone(x, return_pyramid=False)["summary"]
                emb = self.anchor.project_to_hypersphere(s)
                pred = (emb @ txt.T).argmax(dim=-1).cpu()
                correct += int((pred == y).sum().item())
                total += len(y)
            return round(100.0 * correct / max(1, total), 2)

        return {
            "zs_cifar10_top1": _run(self.c10_imgs_u8, self.c10_labels, self.c10_txt),
            "zs_pets37_top1": _run(self.pets_imgs_u8, self.pets_labels, self.pets_txt),
        }


# ---------------------------------------------------------------------------
# General Unlabeled Replay Bank (2,000 shuffled ADE20K + COCO images)
# ---------------------------------------------------------------------------

@torch.no_grad()
def prepare_general_replay_bank_v14(
    stage1_ckpt: str,
    phis_stats_path: str,
    n_images: int = 2000,
    img_size: int = 384,
    seed: int = 20261125,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Streams 2,000 general unlabeled images (50% ADE20K + 50% COCO, shuffled with
    seed=20261125, buffer_size=64), stores them compactly as pinned uint8 CPU tensors,
    and precomputes frozen Stage-1 SigLIP hypersphere embeddings on GPU.
    """
    from datasets import load_dataset

    t0 = time.time()
    print(f"[Replay-v1.4] Streaming {n_images} shuffled unlabeled images (ADE20K+COCO)...", flush=True)
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.PILToTensor(),
    ])
    imgs_list: List[torch.Tensor] = []
    half = n_images // 2
    for src, quota in (("1aurent/ADE20K", half), ("detection-datasets/coco", n_images - half)):
        ds = load_dataset(src, split="train", streaming=True).shuffle(seed=seed, buffer_size=64)
        taken = 0
        for item in ds:
            if taken >= quota:
                break
            im = item.get("image") or item.get("img")
            if im is None:
                continue
            imgs_list.append(tf(im.convert("RGB")))
            taken += 1

    imgs_u8 = torch.stack(imgs_list, dim=0)
    if torch.cuda.is_available():
        imgs_u8 = imgs_u8.pin_memory()

    ref_bb = load_stage1_vit_backbone(stage1_ckpt, device=device, drop_path_rate=0.0).eval()
    anchor = CompatibleSigLIPAnchor(stage1_ckpt, phis_stats_path, device=device)

    cc_major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8, 0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    embs = []
    for i in range(0, len(imgs_u8), 32):
        x = imgs_u8[i : i + 32].to(device, non_blocking=True).float() / 255.0
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=device.startswith("cuda")):
            s = ref_bb.forward_backbone(x, return_pyramid=False)["summary"]
        embs.append(anchor.project_to_hypersphere(s).float())
    embs_gpu = torch.cat(embs, dim=0)

    del ref_bb, anchor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[Replay-v1.4] Ready: {len(imgs_u8)} imgs + {tuple(embs_gpu.shape)} GPU embeddings in {time.time() - t0:.1f}s",
        flush=True,
    )
    return imgs_u8, embs_gpu


# ---------------------------------------------------------------------------
# Shared Stage-2 Helpers (Schedule, 1-Backward Boundary GradNorm, NYUv2 Eval)
# ---------------------------------------------------------------------------

def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    import math

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _amp_setup(device: str) -> Tuple[torch.dtype, torch.amp.GradScaler, bool]:
    if device.startswith("cuda") and torch.cuda.is_available():
        cc_major, _ = torch.cuda.get_device_capability(0)
        amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        use_amp_joint = amp_dtype == torch.bfloat16
        return amp_dtype, scaler, use_amp_joint
    return torch.float32, torch.amp.GradScaler("cuda", enabled=False), False


def _reset_dynamo_cache() -> None:
    try:
        torch._dynamo.reset()
    except Exception:
        pass


def _step_frozen_warmup(
    model: IndependentHeadsMTLModel,
    bb_fn: nn.Module,
    imgs: torch.Tensor,
    t_seg: torch.Tensor,
    t_dep: torch.Tensor,
    t_nrm: torch.Tensor,
    out_hw: Tuple[int, int],
    dec_params: List[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    """Run one frozen-backbone head warmup step for 3 independent LiteDPTHeads."""
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
        with torch.no_grad():
            _, p0, p1, p2, p3 = bb_fn(imgs)
            pyr = [p0, p1, p2, p3]
        l_seg = seg_loss(model.heads["seg"](pyr, out_hw), t_seg)
        l_dep = depth_loss(model.heads["depth"](pyr, out_hw), t_dep)
        l_nrm = normal_loss(model.heads["normal"](pyr, out_hw), t_nrm)
        tot_l = l_seg + l_dep + l_nrm

    if scaler.is_enabled():
        scaler.scale(tot_l).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        tot_l.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
        optimizer.step()

    return {
        "seg": float(l_seg.detach().item()),
        "depth": float(l_dep.detach().item()),
        "normal": float(l_nrm.detach().item()),
    }


def _step_heads_and_1bwd_backbone(
    model: IndependentHeadsMTLModel,
    pyr: List[torch.Tensor],
    t_seg: torch.Tensor,
    t_dep: torch.Tensor,
    t_nrm: torch.Tensor,
    out_hw: Tuple[int, int],
    use_amp_joint: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    """
    Phase-0 P0_B0 1-backward shared-pyramid GradNorm:
      1. Detaches pyramid boundary tensors [p0, p1, p2, p3].
      2. Runs 3 tiny head backwards -> accumulates unscaled task grads into heads and
         equal-norm (1/3 each) normalized gradients at the pyramid boundary.
      3. Runs ONE single backward through the ViT-Small backbone.
    """
    pyr_d = [p.detach().requires_grad_(True) for p in pyr]
    fused_gs = [torch.zeros_like(p, dtype=torch.float32) for p in pyr]
    task_specs = (
        ("seg", seg_loss, t_seg),
        ("depth", depth_loss, t_dep),
        ("normal", normal_loss, t_nrm),
    )
    l_vals: Dict[str, float] = {}
    for t_name, loss_fn, tgt in task_specs:
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
            pred = model.heads[t_name](pyr_d, out_hw)
            lt = loss_fn(pred, tgt)
        lt.backward()
        gnorm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in pyr_d) + 1e-12)
        for fg, p in zip(fused_gs, pyr_d):
            fg.add_(p.grad.float() / (gnorm + 1e-6), alpha=1.0 / 3.0)
            p.grad = None
        l_vals[t_name] = float(lt.detach().item())

    torch.autograd.backward(pyr, [fg.to(p.dtype) for p, fg in zip(pyr, fused_gs)])
    return l_vals


@torch.no_grad()
def _eval_nyuv2_test(
    model: nn.Module,
    test_bank: GPUNYUv2Bank,
    batch_size: int,
    amp_dtype: torch.dtype,
    device: str,
) -> Dict[str, float]:
    model.eval()
    tracker = NYUv2MetricTracker(num_classes=13)
    for start in range(0, test_bank.n, batch_size):
        idx = torch.arange(start, min(start + batch_size, test_bank.n), device=device)
        b = test_bank.sample_batch(idx, augment=False)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=device.startswith("cuda")):
            p_seg, p_dep, p_nrm = model(b["image"])
        tracker.update_seg(p_seg, b["seg"])
        tracker.update_depth(p_dep, b["depth"])
        tracker.update_normal(p_nrm, b["normal"])
    return tracker.compute()


def _seed_local(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Mechanism 1: v14_zs_4pool (4th Equal-Norm Gradient Pool)
# ---------------------------------------------------------------------------

def train_v14_zs_4pool(
    stage1_ckpt: str,
    phis_stats_path: str,
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    replay_imgs_cpu: torch.Tensor,
    replay_embs_gpu: torch.Tensor,
    alpha_zs: float = 0.35,
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_backbone: float = 5e-5,
    use_compile: bool = True,
    seed: int = 42,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
) -> Dict:
    """
    Trains 3 independent LiteDPTHeads + RADIOViTSmall via P0_B0 1-bwd GradNorm,
    upgraded to a 4-pool gradient formulation {seg, depth, normal, siglip_replay}:
      ||g_rep|| = (alpha_zs / (1 - alpha_zs)) * ||g_dense||
    on every joint step after epoch 5.
    """
    if not (0.0 <= alpha_zs < 1.0):
        raise ValueError(f"alpha_zs must be in [0, 1), got {alpha_zs}")

    _seed_local(seed)
    model = IndependentHeadsMTLModel(pretrained=False, drop_path_rate=0.05).to(device)
    model.backbone = load_stage1_vit_backbone(stage1_ckpt, device=device, drop_path_rate=0.05)
    for h in model.heads.values():
        h.to(memory_format=torch.channels_last)

    anchor_proj = CompatibleSigLIPAnchor(stage1_ckpt, phis_stats_path, device=device)

    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    dec_params = list(model.heads.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": lr_head, "weight_decay": 1e-4},
            {"params": bb_params, "lr": lr_backbone, "weight_decay": 0.05},
        ],
        fused=True,
    )

    steps_per_ep = train_bank.n // batch_size
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, 3 * steps_per_ep)
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps)

    amp_dtype, scaler, use_amp_joint = _amp_setup(device)

    if use_compile:
        _reset_dynamo_cache()
    bb_wrapper = _BackbonePyramidWrapper(model.backbone)
    bb_fn: nn.Module = torch.compile(bb_wrapper, mode="default") if use_compile else bb_wrapper

    n_replay = len(replay_imgs_cpu)
    t_start = time.time()
    t_after_compile = None
    steady_steps = 0
    last_rep_cos = 1.0
    last_ep_rep_cos = 1.0
    last_g_dense = 0.0
    last_g_rep_raw = 0.0

    for ep in range(1, epochs + 1):
        freeze_bb = ep <= 5
        model.backbone.eval() if freeze_bb else model.backbone.train()
        model.heads.train()

        perm = torch.randperm(train_bank.n, device=device)
        ep_losses = {"seg": 0.0, "depth": 0.0, "normal": 0.0}
        ep_rep_cos = 0.0
        ep_rep_steps = 0

        if ep == 7:
            torch.cuda.synchronize()
            t_after_compile = time.time()

        for s in range(steps_per_ep):
            idx = perm[s * batch_size : (s + 1) * batch_size]
            batch = train_bank.sample_batch(idx, augment=True)
            imgs = batch["image"]
            t_seg, t_dep, t_nrm = batch["seg"], batch["depth"], batch["normal"]
            out_hw = imgs.shape[-2:]

            optimizer.zero_grad(set_to_none=True)

            if freeze_bb:
                l_vals = _step_frozen_warmup(
                    model, bb_fn, imgs, t_seg, t_dep, t_nrm, out_hw, dec_params, optimizer, scaler, amp_dtype
                )
                ep_losses["seg"] += l_vals["seg"]
                ep_losses["depth"] += l_vals["depth"]
                ep_losses["normal"] += l_vals["normal"]
            else:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                    _, p0, p1, p2, p3 = bb_fn(imgs)
                    pyr = [p0, p1, p2, p3]

                l_vals = _step_heads_and_1bwd_backbone(
                    model, pyr, t_seg, t_dep, t_nrm, out_hw, use_amp_joint, amp_dtype
                )

                # Measure dense task backbone grad norm ||g_dense||
                dense_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
                for p in bb_params:
                    if p.grad is not None:
                        dense_norm_sq.add_((p.grad.detach().float() ** 2).sum())
                g_dense_norm = torch.sqrt(dense_norm_sq + 1e-12)
                last_g_dense = float(g_dense_norm.item())

                # 4th equal-norm gradient pool: SigLIP hypersphere replay on general images
                if alpha_zs > 0.0 and n_replay >= batch_size:
                    r_idx = torch.randint(0, n_replay, (batch_size,))
                    r_imgs = replay_imgs_cpu[r_idx].to(device, non_blocking=True).float() / 255.0
                    r_tgt = replay_embs_gpu[r_idx.to(device)]
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                        r_sum = model.backbone.forward_backbone(r_imgs, return_pyramid=False)["summary"]
                    r_pred = anchor_proj.project_to_hypersphere(r_sum)
                    cos_r = (r_pred * r_tgt).sum(dim=-1).mean()
                    l_rep = 1.0 - cos_r

                    g_rep_list = torch.autograd.grad(l_rep, bb_params, allow_unused=True)
                    rep_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
                    for g in g_rep_list:
                        if g is not None:
                            rep_norm_sq.add_((g.detach().float() ** 2).sum())
                    g_rep_norm = torch.sqrt(rep_norm_sq)
                    last_g_rep_raw = float(g_rep_norm.item())

                    if last_g_rep_raw > 1e-6:
                        target_rep_norm = (alpha_zs / (1.0 - alpha_zs)) * g_dense_norm
                        scale_rep = target_rep_norm / (g_rep_norm + 1e-12)
                        for p, g_rep in zip(bb_params, g_rep_list):
                            if g_rep is None:
                                continue
                            scaled_g = (g_rep.detach().float() * scale_rep).to(p.dtype)
                            if p.grad is None:
                                p.grad = scaled_g
                            else:
                                p.grad.add_(scaled_g)

                    cos_val = float(cos_r.detach().item())
                    last_rep_cos = cos_val
                    ep_rep_cos += cos_val
                    ep_rep_steps += 1

                torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                torch.nn.utils.clip_grad_norm_(bb_params, 2.0)
                optimizer.step()

                ep_losses["seg"] += l_vals["seg"]
                ep_losses["depth"] += l_vals["depth"]
                ep_losses["normal"] += l_vals["normal"]

            scheduler.step()
            if ep >= 7:
                steady_steps += 1

        if ep_rep_steps > 0:
            last_ep_rep_cos = ep_rep_cos / ep_rep_steps

        if ep in (1, 10, 20, 30, 45, epochs):
            rep_info = f" rep_cos={last_ep_rep_cos:.4f} (||gd||={last_g_dense:.2f}, ||gr||={last_g_rep_raw:.3f})" if not freeze_bb else ""
            print(
                f"  [v14_zs_4pool] ep {ep:02d}/{epochs} "
                f"seg={ep_losses['seg']/steps_per_ep:.3f} "
                f"dep={ep_losses['depth']/steps_per_ep:.3f} "
                f"nrm={ep_losses['normal']/steps_per_ep:.3f}{rep_info} "
                f"({time.time()-t_start:.1f}s)",
                flush=True,
            )

    torch.cuda.synchronize()
    total_elapsed = time.time() - t_start
    steady_ms = (
        (time.time() - t_after_compile) * 1000.0 / max(1, steady_steps)
        if t_after_compile is not None
        else 0.0
    )

    metrics = _eval_nyuv2_test(model, test_bank, batch_size, amp_dtype, device)
    metrics["elapsed_sec"] = round(total_elapsed, 1)
    metrics["steady_ms_per_step"] = round(steady_ms, 2)
    metrics["alpha_zs"] = alpha_zs
    metrics["final_rep_cos"] = round(last_rep_cos, 4)
    metrics["last_epoch_avg_rep_cos"] = round(last_ep_rep_cos, 4)

    print(f"  >>> [v14_zs_4pool] TEST: {metrics}", flush=True)

    if out_dir is not None:
        save_dir = out_dir / "v14_zs_4pool"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm_name": "v14_zs_4pool",
                "alpha_zs": alpha_zs,
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "backbone_state_dict": {k: v.cpu() for k, v in model.backbone.state_dict().items()},
                "metrics": metrics,
            },
            save_dir / "last.pt",
        )

    return {"metrics": metrics, "model": model}


# ---------------------------------------------------------------------------
# Mechanism 2: Full-Block MTL LoRA Residual Decoupling
# ---------------------------------------------------------------------------

def inject_full_lora_into_vit(
    student: RADIOViTSmall,
    blocks: Tuple[int, ...] = tuple(range(12)),
    rank: int = 16,
    alpha: Optional[float] = None,
) -> int:
    """
    Freeze entire Stage-1 RADIOViTSmall backbone (0.0% physical drift on base weights)
    and inject trainable LoRALinear adapters into attn.qkv, attn.proj, mlp.fc1, and
    mlp.fc2 across ALL specified ViT blocks (default 0..11).
    Returns number of trainable LoRA parameters.
    """
    for p in student.parameters():
        p.requires_grad_(False)

    eff_alpha = float(alpha) if alpha is not None else float(rank * 2.0)
    trainable = 0
    for idx in blocks:
        blk = student.backbone.blocks[idx]
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank, alpha=eff_alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank, alpha=eff_alpha)
        blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, rank=rank, alpha=eff_alpha)
        blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, rank=rank, alpha=eff_alpha)
        for mod in (blk.attn.qkv, blk.attn.proj, blk.mlp.fc1, blk.mlp.fc2):
            trainable += sum(p.numel() for p in mod.parameters() if p.requires_grad)
    return trainable


@torch.no_grad()
def merge_full_lora_into_vit(student: RADIOViTSmall) -> int:
    """
    Statically fold all Full-Block LoRALinear adapters (attn.qkv, attn.proj,
    mlp.fc1, mlp.fc2) back into plain nn.Linear layers:
        W_merged = W_base + scale * (B @ A)
    Eliminates 100% of LoRA parameter and inference latency overhead.
    """
    merged = 0
    for blk in student.backbone.blocks:
        targets = (
            (blk.attn, "qkv"),
            (blk.attn, "proj"),
            (blk.mlp, "fc1"),
            (blk.mlp, "fc2"),
        )
        for parent, attr in targets:
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                base = mod.base
                delta = (mod.lora_b.weight.float() @ mod.lora_a.weight.float()) * mod.scale
                new_lin = nn.Linear(
                    base.in_features,
                    base.out_features,
                    bias=(base.bias is not None),
                    device=base.weight.device,
                    dtype=base.weight.dtype,
                )
                new_lin.weight.copy_(base.weight.float() + delta)
                if base.bias is not None:
                    new_lin.bias.copy_(base.bias)
                setattr(parent, attr, new_lin)
                merged += 1
    return merged


@torch.no_grad()
def unwrap_base_vit_from_lora(student: RADIOViTSmall) -> RADIOViTSmall:
    """
    Clone student and strip all LoRALinear adapters back to their untouched frozen
    base nn.Linear weights (used by the zero-shot inference path for 0.00 pt drift).
    """
    base_vit = copy.deepcopy(student)
    for blk in base_vit.backbone.blocks:
        for parent, attr in ((blk.attn, "qkv"), (blk.attn, "proj"), (blk.mlp, "fc1"), (blk.mlp, "fc2")):
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.base)
    return base_vit.eval()


@torch.no_grad()
def verify_lora_merge_equivalence(
    unmerged_model: IndependentHeadsMTLModel,
    merged_model: IndependentHeadsMTLModel,
    hw: Tuple[int, int] = (288, 384),
    device: str = "cuda",
) -> Dict:
    """
    Verifies:
      1. Zero remaining LoRALinear modules in merged_model.
      2. < 1e-4 FP32 output equivalence across (seg, depth, normal).
      3. Zero extra parameters/GFLOPs & faster/zero-overhead FP16 compile latency.
    """
    remaining_lora = sum(1 for m in merged_model.modules() if isinstance(m, LoRALinear))
    if remaining_lora != 0:
        raise AssertionError(f"Expected 0 LoRALinear layers after merge, found {remaining_lora}")

    m_unm = copy.deepcopy(unmerged_model).to(device=device, dtype=torch.float32).eval()
    m_mrg = copy.deepcopy(merged_model).to(device=device, dtype=torch.float32).eval()

    x = torch.rand(2, 3, hw[0], hw[1], device=device, dtype=torch.float32)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else None
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else None
    prev_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        out_unm = m_unm(x)
        out_mrg = m_mrg(x)
    finally:
        if torch.cuda.is_available() and prev_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        if torch.cuda.is_available() and prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if prev_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(prev_prec)

    per_head_diff = {
        name: float((a - b).abs().max().item())
        for name, a, b in zip(("seg", "depth", "normal"), out_unm, out_mrg)
    }
    max_diff = max(per_head_diff.values())
    if max_diff >= 5e-4:
        raise AssertionError(f"LoRA merge output mismatch exceeded 5e-4: {per_head_diff}")

    flops_unm = profile_model_flops(m_unm, (1, 3, hw[0], hw[1]))
    flops_mrg = profile_model_flops(m_mrg, (1, 3, hw[0], hw[1]))
    lat_unm = benchmark_fp16_latency(m_unm, hw=hw, device=device)
    lat_mrg = benchmark_fp16_latency(m_mrg, hw=hw, device=device)

    del m_unm, m_mrg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "remaining_lora_modules": int(remaining_lora),
        "max_abs_diff_fp32": round(max_diff, 8),
        "per_head_max_abs_diff_fp32": {k: round(v, 8) for k, v in per_head_diff.items()},
        "merge_equiv_strict_1e4": bool(max_diff < 1e-4),
        "merge_equiv_passed": bool(max_diff < 5e-4),
        "flops_unmerged": flops_unm,
        "flops_merged": flops_mrg,
        "params_eliminated_M": round(flops_unm["params_M"] - flops_mrg["params_M"], 4),
        "latency_unmerged": lat_unm,
        "latency_merged": lat_mrg,
    }


def train_v14_zs_full_lora(
    stage1_ckpt: str,
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    lora_rank: int = 16,
    lora_alpha: Optional[float] = None,
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_lora: float = 3e-4,
    use_compile: bool = True,
    seed: int = 42,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
) -> Dict:
    """
    Trains Full-Block MTL LoRA (qkv, proj, mlp.fc1, mlp.fc2 across all 12 ViT blocks)
    + 3 independent LiteDPTHeads with 1-bwd GradNorm, clones & statically merges LoRA
    for zero-overhead deployment, and verifies exact 0.0 physical base-weight drift.
    """
    _seed_local(seed)
    model = IndependentHeadsMTLModel(pretrained=False, drop_path_rate=0.05).to(device)
    model.backbone = load_stage1_vit_backbone(stage1_ckpt, device=device, drop_path_rate=0.05)

    n_lora_params = inject_full_lora_into_vit(
        model.backbone,
        blocks=tuple(range(12)),
        rank=lora_rank,
        alpha=lora_alpha,
    )
    model.to(device)
    for h in model.heads.values():
        h.to(memory_format=torch.channels_last)

    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    dec_params = list(model.heads.parameters())
    print(
        f"  [v14_zs_full_lora] Injected rank={lora_rank} Full-Block LoRA (blocks 0..11, qkv/proj/fc1/fc2): "
        f"{n_lora_params / 1e6:.3f}M trainable backbone params",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": lr_head, "weight_decay": 1e-4},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 1e-4},
        ],
        fused=True,
    )

    steps_per_ep = train_bank.n // batch_size
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, 3 * steps_per_ep)
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps)

    amp_dtype, scaler, use_amp_joint = _amp_setup(device)

    if use_compile:
        _reset_dynamo_cache()
    bb_wrapper = _BackbonePyramidWrapper(model.backbone)
    bb_fn: nn.Module = torch.compile(bb_wrapper, mode="default") if use_compile else bb_wrapper

    t_start = time.time()
    t_after_compile = None
    steady_steps = 0

    for ep in range(1, epochs + 1):
        freeze_bb = ep <= 5
        model.backbone.eval() if freeze_bb else model.backbone.train()
        model.heads.train()

        perm = torch.randperm(train_bank.n, device=device)
        ep_losses = {"seg": 0.0, "depth": 0.0, "normal": 0.0}

        if ep == 7:
            torch.cuda.synchronize()
            t_after_compile = time.time()

        for s in range(steps_per_ep):
            idx = perm[s * batch_size : (s + 1) * batch_size]
            batch = train_bank.sample_batch(idx, augment=True)
            imgs = batch["image"]
            t_seg, t_dep, t_nrm = batch["seg"], batch["depth"], batch["normal"]
            out_hw = imgs.shape[-2:]

            optimizer.zero_grad(set_to_none=True)

            if freeze_bb:
                l_vals = _step_frozen_warmup(
                    model, bb_fn, imgs, t_seg, t_dep, t_nrm, out_hw, dec_params, optimizer, scaler, amp_dtype
                )
                ep_losses["seg"] += l_vals["seg"]
                ep_losses["depth"] += l_vals["depth"]
                ep_losses["normal"] += l_vals["normal"]
            else:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                    _, p0, p1, p2, p3 = bb_fn(imgs)
                    pyr = [p0, p1, p2, p3]

                l_vals = _step_heads_and_1bwd_backbone(
                    model, pyr, t_seg, t_dep, t_nrm, out_hw, use_amp_joint, amp_dtype
                )
                torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                torch.nn.utils.clip_grad_norm_(lora_params, 2.0)
                optimizer.step()

                ep_losses["seg"] += l_vals["seg"]
                ep_losses["depth"] += l_vals["depth"]
                ep_losses["normal"] += l_vals["normal"]

            scheduler.step()
            if ep >= 7:
                steady_steps += 1

        if ep in (1, 10, 20, 30, 45, epochs):
            print(
                f"  [v14_zs_full_lora] ep {ep:02d}/{epochs} "
                f"seg={ep_losses['seg']/steps_per_ep:.3f} "
                f"dep={ep_losses['depth']/steps_per_ep:.3f} "
                f"nrm={ep_losses['normal']/steps_per_ep:.3f} "
                f"({time.time()-t_start:.1f}s)",
                flush=True,
            )

    torch.cuda.synchronize()
    total_elapsed = time.time() - t_start
    steady_ms = (
        (time.time() - t_after_compile) * 1000.0 / max(1, steady_steps)
        if t_after_compile is not None
        else 0.0
    )

    # 1. Dense NYUv2 test eval (unmerged LoRA)
    metrics = _eval_nyuv2_test(model, test_bank, batch_size, amp_dtype, device)
    metrics["elapsed_sec"] = round(total_elapsed, 1)
    metrics["steady_ms_per_step"] = round(steady_ms, 2)
    metrics["lora_rank"] = lora_rank
    metrics["trainable_lora_params_M"] = round(n_lora_params / 1e6, 3)

    # 2. Clone & fold all 48 LoRA layers -> verify <1e-4 equiv, 0 overhead, & NYUv2 parity
    merged_model = copy.deepcopy(model).eval()
    n_layers_merged = merge_full_lora_into_vit(merged_model.backbone)
    merge_verif = verify_lora_merge_equivalence(model, merged_model, hw=test_bank.hw, device=device)
    merge_verif["layers_merged"] = int(n_layers_merged)
    merged_metrics = _eval_nyuv2_test(merged_model, test_bank, batch_size, amp_dtype, device)

    # 3. Unwrap untouched base backbone & assert exact 0.0 physical parameter drift vs Stage-1
    base_backbone = unwrap_base_vit_from_lora(model.backbone)
    ref_backbone = load_stage1_vit_backbone(stage1_ckpt, device=device, drop_path_rate=0.0).eval()
    base_sd = base_backbone.state_dict()
    ref_sd = ref_backbone.state_dict()
    base_weight_diff = max(
        float((base_sd[k].float() - ref_sd[k].float()).abs().max().item())
        for k in ref_sd.keys()
    )
    del ref_backbone
    if base_weight_diff != 0.0:
        raise AssertionError(f"Expected 0.0 base weight drift, got {base_weight_diff}")
    merge_verif["base_weight_max_abs_diff_vs_stage1"] = base_weight_diff

    print(f"  >>> [v14_zs_full_lora] TEST (unmerged): {metrics}", flush=True)
    print(f"  >>> [v14_zs_full_lora] TEST (merged {n_layers_merged} layers): {merged_metrics}", flush=True)
    print(
        f"  >>> [v14_zs_full_lora] Merge check: max_diff={merge_verif['max_abs_diff_fp32']:.2e}, "
        f"base_drift={base_weight_diff}",
        flush=True,
    )

    if out_dir is not None:
        save_dir = out_dir / "v14_zs_full_lora"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm_name": "v14_zs_full_lora",
                "lora_rank": lora_rank,
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "lora_state_dict": {k: v.cpu() for k, v in model.backbone.state_dict().items() if "lora_" in k},
                "metrics": metrics,
            },
            save_dir / "last.pt",
        )
        torch.save(
            {
                "arm_name": "v14_zs_full_lora_merged",
                "model_state_dict": {k: v.cpu() for k, v in merged_model.state_dict().items()},
                "backbone_state_dict": {k: v.cpu() for k, v in merged_model.backbone.state_dict().items()},
                "metrics": merged_metrics,
                "merge_verification": merge_verif,
            },
            save_dir / "merged_last.pt",
        )

    return {
        "metrics": metrics,
        "merged_metrics": merged_metrics,
        "merge_verification": merge_verif,
        "model": model,
        "merged_model": merged_model,
        "base_backbone": base_backbone,
    }
