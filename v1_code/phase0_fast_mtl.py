"""
Phase 0 Engineering Optimization Suite:
  - Route C1: SharedLiteDPTNeck + 3x LightTaskBranch (cuts ~22% total GFLOPs vs 3x independent heads)
  - Route C3: Static LoRA weight fusion (merge_lora_into_vit -> 0 extra latency)
  - Route B1: Shared-Feature 1-Backward Gradient Normalization (replaces 3x full backbone backwards!)
  - Route B2: GPU-Resident NYUv2 Bank + torch.compile + native SDPA + fused AdamW + channels_last
  - Route A1: SigLIP Zero-Shot Feature Anchor Regularization (in-domain self-anchor & general replay)
"""

from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from phis import PHISParams
from stage2_mtl import (
    LiteDPTHead,
    LoRALinear,
    NYUv2MetricTracker,
    depth_loss,
    normal_loss,
    seg_loss,
)
from student_radio import MLPAdaptor, RADIOViTSmall


# ---------------------------------------------------------------------------
# Route C1: Unified Shared FPN Neck + Lightweight Task Branches
# ---------------------------------------------------------------------------

class SharedLiteDPTNeck(nn.Module):
    """
    Single shared multi-scale FPN neck replacing 3 duplicated DPT necks.
    Takes 4 intermediate ViT-Small pyramid tensors [B, 384, H/16, W/16] and
    outputs a shared 1/4-res fused feature map [B, mid_dim, H/4, W/4].
    """

    def __init__(self, in_dim: int = 384, mid_dim: int = 128):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, mid_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, mid_dim),
                nn.GELU(),
            )
            for _ in range(4)
        ])
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.same = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.fuse3 = self._conv_block(mid_dim)
        self.fuse2 = self._conv_block(mid_dim)
        self.fuse1 = self._conv_block(mid_dim)

    @staticmethod
    def _conv_block(c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c),
            nn.GELU(),
        )

    def forward(self, pyramid: List[torch.Tensor]) -> torch.Tensor:
        f0 = self.up4(self.projs[0](pyramid[0]))
        f1 = self.up2(self.projs[1](pyramid[1]))
        f2 = self.same(self.projs[2](pyramid[2]))
        f3 = self.down2(self.projs[3](pyramid[3]))

        x = self.fuse3(f2 + F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse2(f1 + F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse1(f0 + F.interpolate(x, size=f0.shape[-2:], mode="bilinear", align_corners=False))
        return x


class LightTaskBranch(nn.Module):
    """Ultra-light per-task prediction head (~74K params) on top of SharedLiteDPTNeck."""

    def __init__(self, in_dim: int = 128, out_channels: int = 13):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_dim, in_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, in_dim // 2),
            nn.GELU(),
            nn.Conv2d(in_dim // 2, out_channels, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        logits = self.head(feat)
        if logits.shape[-2:] != out_hw:
            logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
        return logits


class SharedNeckMTLModel(nn.Module):
    """Unified 1x ViT-Small + 1x SharedLiteDPTNeck + 3x LightTaskBranch (+ optional SigLIP adaptor)."""

    def __init__(self, pretrained: bool = False, drop_path_rate: float = 0.05, mid_dim: int = 128):
        super().__init__()
        self.backbone = RADIOViTSmall(pretrained=pretrained, drop_path_rate=drop_path_rate)
        self.neck = SharedLiteDPTNeck(in_dim=384, mid_dim=mid_dim)
        self.branches = nn.ModuleDict({
            "seg": LightTaskBranch(mid_dim, 13),
            "depth": LightTaskBranch(mid_dim, 1),
            "normal": LightTaskBranch(mid_dim, 3),
        })

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone.forward_backbone(x, return_pyramid=True)
        feat = self.neck(out["pyramid"])
        hw = x.shape[-2:]
        return (
            self.branches["seg"](feat, hw),
            self.branches["depth"](feat, hw),
            self.branches["normal"](feat, hw),
        )


class IndependentHeadsMTLModel(nn.Module):
    """v1 Baseline architecture (1x ViT-Small + 3x independent LiteDPTHead) for exact apples-to-apples comparison."""

    def __init__(self, pretrained: bool = False, drop_path_rate: float = 0.05, mid_dim: int = 128):
        super().__init__()
        self.backbone = RADIOViTSmall(pretrained=pretrained, drop_path_rate=drop_path_rate)
        self.heads = nn.ModuleDict({
            "seg": LiteDPTHead(384, mid_dim, 13),
            "depth": LiteDPTHead(384, mid_dim, 1),
            "normal": LiteDPTHead(384, mid_dim, 3),
        })

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone.forward_backbone(x, return_pyramid=True)
        pyr = out["pyramid"]
        hw = x.shape[-2:]
        return (
            self.heads["seg"](pyr, hw),
            self.heads["depth"](pyr, hw),
            self.heads["normal"](pyr, hw),
        )


# ---------------------------------------------------------------------------
# Route C3: Static LoRA Reparameterization (0 extra inference latency)
# ---------------------------------------------------------------------------

@torch.no_grad()
def merge_lora_into_vit(student: RADIOViTSmall) -> int:
    """
    Statically fold all LoRALinear wrappers back into plain nn.Linear layers:
        W_merged = W_base + (alpha / rank) * (B @ A)
    Returns number of merged linear layers.
    """
    merged = 0
    for blk in student.backbone.blocks:
        for attr in ("qkv", "proj"):
            mod = getattr(blk.attn, attr)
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
                setattr(blk.attn, attr, new_lin)
                merged += 1
    return merged


# ---------------------------------------------------------------------------
# Route B2: GPU-Resident NYUv2 Tensor Bank (Zero DataLoader / CPU Overhead)
# ---------------------------------------------------------------------------

class GPUNYUv2Bank:
    """
    Stores the entire NYUv2 split compactly in GPU VRAM (~1.0 GB for train)
    and runs identical synchronized augmentations directly on GPU.
    """

    def __init__(self, samples: List[Dict[str, torch.Tensor]], device: str = "cuda"):
        self.n = len(samples)
        self.device = torch.device(device)
        # Compact GPU storage (exact same precision semantics as v1)
        self.images = torch.stack([s["image"] for s in samples]).to(self.device, dtype=torch.float16)
        self.segs = torch.stack([s["seg"] for s in samples]).to(self.device, dtype=torch.int8)
        self.depths = torch.stack([s["depth"] for s in samples]).to(self.device, dtype=torch.float16)
        self.normals = torch.stack([s["normal"] for s in samples]).to(self.device, dtype=torch.float16)
        self.hw = (int(self.images.shape[-2]), int(self.images.shape[-1]))

    def sample_batch(self, indices: torch.Tensor, augment: bool = True) -> Dict[str, torch.Tensor]:
        imgs = self.images[indices].float()
        segs = self.segs[indices].long()
        deps = self.depths[indices].float()
        nrms = self.normals[indices].float()
        if not augment:
            return {"image": imgs, "seg": segs, "depth": deps, "normal": nrms}

        B, _, H, W = imgs.shape
        # Synchronized per-sample horizontal flip (vectorized GPU mask)
        flip_mask = torch.rand(B, device=self.device) < 0.5
        if flip_mask.any():
            imgs[flip_mask] = torch.flip(imgs[flip_mask], dims=[3])
            segs[flip_mask] = torch.flip(segs[flip_mask], dims=[2])
            deps[flip_mask] = torch.flip(deps[flip_mask], dims=[2])
            nrms[flip_mask] = torch.flip(nrms[flip_mask], dims=[3])
            nrms[flip_mask, 0] = -nrms[flip_mask, 0]

        # Synchronized random scale crop (exact v1 distribution: p=0.7, scale in [0.82, 1.0])
        # Vectorized via single affine grid_sample kernel!
        crop_mask = torch.rand(B, device=self.device) < 0.7
        if crop_mask.any():
            scales = torch.ones(B, device=self.device)
            s_rand = torch.empty(int(crop_mask.sum().item()), device=self.device).uniform_(0.82, 1.0)
            scales[crop_mask] = s_rand
            # Random center shift inside valid crop region: [- (1 - s), +(1 - s)]
            max_shift = 1.0 - scales
            tx = (torch.rand(B, device=self.device) * 2.0 - 1.0) * max_shift
            ty = (torch.rand(B, device=self.device) * 2.0 - 1.0) * max_shift

            theta = torch.zeros(B, 2, 3, device=self.device)
            theta[:, 0, 0] = scales
            theta[:, 1, 1] = scales
            theta[:, 0, 2] = tx
            theta[:, 1, 2] = ty
            grid = F.affine_grid(theta, size=(B, 1, H, W), align_corners=False)

            imgs = F.grid_sample(imgs, grid, mode="bilinear", padding_mode="border", align_corners=False)
            segs = F.grid_sample(segs.float().unsqueeze(1), grid, mode="nearest", padding_mode="border", align_corners=False).squeeze(1).long()
            deps = F.grid_sample(deps.unsqueeze(1), grid, mode="nearest", padding_mode="border", align_corners=False).squeeze(1) * scales.view(B, 1, 1)
            nrms = F.grid_sample(nrms, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # Synchronized mild photometric jitter on RGB only (p=0.5, [0.88, 1.12])
        jit_mask = torch.rand(B, device=self.device) < 0.5
        if jit_mask.any():
            bright = torch.ones(B, 1, 1, 1, device=self.device)
            bright[jit_mask] = torch.empty((int(jit_mask.sum().item()), 1, 1, 1), device=self.device).uniform_(0.88, 1.12)
            imgs = (imgs * bright).clamp(0.0, 1.0)

        return {"image": imgs, "seg": segs, "depth": deps, "normal": nrms}


# ---------------------------------------------------------------------------
# Route A1: Frozen E3 SigLIP Feature Anchor Helper
# ---------------------------------------------------------------------------

class FrozenSigLIPAnchor(nn.Module):
    """
    Holds frozen Stage-1 SigLIP Summary Adaptor + PHI-S inverse to map any
    student [CLS] vector [B, 384] onto the L2-normalized SigLIP text hypersphere [B, 1152].
    """

    def __init__(self, stage1_ckpt: str, phis_stats_path: str, device: str = "cuda"):
        super().__init__()
        ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
        self.adaptor = MLPAdaptor(384, 1152, hidden_dim=1024)
        self.adaptor.load_state_dict(ck["siglip_sum_adaptor"], strict=True)
        for p in self.adaptor.parameters():
            p.requires_grad_(False)
        self.adaptor.eval().to(device)

        phis_raw = torch.load(phis_stats_path, map_location="cpu", weights_only=False)
        self.phis_sig = PHISParams.from_state_dict(phis_raw["params"]["siglip_sum"]).to(device)

    def project_to_hypersphere(self, summary_384: torch.Tensor) -> torch.Tensor:
        pred_phis = self.adaptor(summary_384.float()).float()
        pred_raw = self.phis_sig.inverse(pred_phis)
        return F.normalize(pred_raw, dim=-1)


class _BackbonePyramidWrapper(nn.Module):
    """Exposes RADIOViTSmall.forward_backbone(..., return_pyramid=True) via forward() for torch.compile."""

    def __init__(self, backbone: RADIOViTSmall):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone.forward_backbone(x, return_pyramid=True)
        p0, p1, p2, p3 = out["pyramid"]
        return out["summary"], p0, p1, p2, p3


# ---------------------------------------------------------------------------
# Fast Phase-0 Trainer (Shared-Feature 1-Backward GradNorm + Compile + Anchor)
# ---------------------------------------------------------------------------

def train_phase0_joint_mtl(
    arm_name: str,
    stage1_ckpt: str,
    phis_stats_path: str,
    train_bank: GPUNYUv2Bank,
    test_bank: GPUNYUv2Bank,
    shared_neck: bool = True,
    use_compile: bool = True,
    nyu_anchor_weight: float = 0.0,
    replay_imgs_cpu: Optional[torch.Tensor] = None,
    replay_embs_gpu: Optional[torch.Tensor] = None,
    replay_weight: float = 0.0,
    replay_every: int = 2,
    epochs: int = 60,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_backbone: float = 5e-5,
    seed: int = 42,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
) -> Dict:
    """
    Highly optimized Stage-2 Balanced Joint MTL trainer supporting:
      - P0_B0: shared_neck=False, nyu_anchor_weight=0, replay_weight=0 (pure training speed ablation)
      - P0_C0: shared_neck=True,  nyu_anchor_weight=0, replay_weight=0 (pure shared-neck ablation)
      - P0_A0a: shared_neck=True, nyu_anchor_weight>0, replay_weight=0 (in-domain self-anchor)
      - P0_A0b: shared_neck=True, nyu_anchor_weight>0, replay_weight>0 (general unlabeled replay anchor)
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Build model & load Stage-1 E3 backbone
    if shared_neck:
        model: nn.Module = SharedNeckMTLModel(pretrained=False, drop_path_rate=0.05).to(device)
    else:
        model = IndependentHeadsMTLModel(pretrained=False, drop_path_rate=0.05).to(device)

    ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    model.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)

    # Convert CNN neck/heads to channels_last for faster Tensor Core Conv2d
    if shared_neck:
        model.neck.to(memory_format=torch.channels_last)
        for b in model.branches.values():
            b.to(memory_format=torch.channels_last)
    else:
        for h in model.heads.values():
            h.to(memory_format=torch.channels_last)

    # Setup frozen E3 reference for feature anchor regularization
    anchor_proj: Optional[FrozenSigLIPAnchor] = None
    ref_nyu_embs: Optional[torch.Tensor] = None
    ref_backbone: Optional[RADIOViTSmall] = None
    if nyu_anchor_weight > 0.0 or replay_weight > 0.0:
        anchor_proj = FrozenSigLIPAnchor(stage1_ckpt, phis_stats_path, device=device)
        if nyu_anchor_weight > 0.0:
            # Keep a lightweight frozen E3 ViT-Small (43MB BF16) to compute exact augmented-view reference
            ref_backbone = RADIOViTSmall(pretrained=False, drop_path_rate=0.0).to(device).eval()
            ref_backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
            for p in ref_backbone.parameters():
                p.requires_grad_(False)

    # Param groups: backbone vs decoder(s)
    bb_params = list(model.backbone.parameters())
    if shared_neck:
        dec_params = list(model.neck.parameters()) + list(model.branches.parameters())
    else:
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

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cc_major, _ = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    # Optional torch.compile on backbone (via forward() wrapper!) and shared neck
    bb_wrapper = _BackbonePyramidWrapper(model.backbone)
    bb_fn: nn.Module = torch.compile(bb_wrapper, mode="default") if use_compile else bb_wrapper
    neck_fn: Optional[nn.Module] = None
    if shared_neck:
        neck_fn = torch.compile(model.neck, mode="default") if use_compile else model.neck

    # Safe autocast: native BF16 on Ampere/Ada/Hopper (L4/A100); FP32 fallback on Turing (T4) for 1-bwd unscaled grads
    use_amp_joint = amp_dtype == torch.bfloat16

    t_start = time.time()
    t_after_warmup_compile = None
    steady_steps = 0
    last_anchor_cos = 1.0
    last_replay_cos = 1.0
    global_step = 0
    n_replay = len(replay_imgs_cpu) if replay_imgs_cpu is not None else 0

    for ep in range(1, epochs + 1):
        freeze_bb = ep <= 5
        if freeze_bb:
            model.backbone.eval()
        else:
            model.backbone.train()
        if shared_neck:
            model.neck.train()
            model.branches.train()
        else:
            model.heads.train()

        perm = torch.randperm(train_bank.n, device=device)
        ep_losses = {"seg": 0.0, "depth": 0.0, "normal": 0.0}

        if ep == 7:
            torch.cuda.synchronize()
            t_after_warmup_compile = time.time()

        for s in range(steps_per_ep):
            idx = perm[s * batch_size : (s + 1) * batch_size]
            batch = train_bank.sample_batch(idx, augment=True)
            imgs = batch["image"]
            t_seg = batch["seg"]
            t_dep = batch["depth"]
            t_nrm = batch["normal"]
            out_hw = imgs.shape[-2:]

            optimizer.zero_grad(set_to_none=True)

            if freeze_bb:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    with torch.no_grad():
                        _, p0, p1, p2, p3 = bb_fn(imgs)
                        pyr = [p0, p1, p2, p3]
                    if shared_neck:
                        feat = neck_fn(pyr)
                        l_seg = seg_loss(model.branches["seg"](feat, out_hw), t_seg)
                        l_dep = depth_loss(model.branches["depth"](feat, out_hw), t_dep)
                        l_nrm = normal_loss(model.branches["normal"](feat, out_hw), t_nrm)
                    else:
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
            else:
                # ---------------------------------------------------------------
                # Route B1: Shared-Feature 1-Backward Gradient Normalization!
                #   1. Backbone (+ SharedNeck) forward ONCE.
                #   2. Detach shared feature boundary -> 3 tiny head backwards ->
                #      L2-normalize each task's boundary gradient & fuse 1/3 each.
                #   3. ONE single backward pass through SharedNeck + ViT-Small!
                # ---------------------------------------------------------------
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                    summary, p0, p1, p2, p3 = bb_fn(imgs)
                    pyr = [p0, p1, p2, p3]

                    if shared_neck:
                        shared_feat = neck_fn(pyr)
                    else:
                        shared_feat = None

                    # Optional in-domain SigLIP anchor on NYUv2 [CLS]
                    l_anchor = None
                    if nyu_anchor_weight > 0.0 and anchor_proj is not None and ref_backbone is not None:
                        with torch.no_grad():
                            ref_sum = ref_backbone.forward_backbone(imgs, return_pyramid=False)["summary"]
                            ref_emb = anchor_proj.project_to_hypersphere(ref_sum)
                        stu_emb = anchor_proj.project_to_hypersphere(summary)
                        cos_a = (stu_emb * ref_emb).sum(dim=-1).mean()
                        l_anchor = 1.0 - cos_a
                        last_anchor_cos = float(cos_a.detach().item())

                if shared_neck:
                    assert shared_feat is not None
                    feat_d = shared_feat.detach().requires_grad_(True)
                    fused_g = torch.zeros_like(feat_d, dtype=torch.float32)

                    task_specs = (
                        ("seg", seg_loss, t_seg),
                        ("depth", depth_loss, t_dep),
                        ("normal", normal_loss, t_nrm),
                    )
                    l_vals: Dict[str, float] = {}
                    for t_name, loss_fn, tgt in task_specs:
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                            pred = model.branches[t_name](feat_d, out_hw)
                            lt = loss_fn(pred, tgt)
                        lt.backward()
                        g = feat_d.grad.float()
                        gnorm = g.norm() + 1e-6
                        fused_g.add_(g / gnorm, alpha=1.0 / 3.0)
                        feat_d.grad = None
                        l_vals[t_name] = float(lt.detach().item())

                    # Single backward through SharedNeck + ViT-Small (+ optional in-domain anchor!)
                    if l_anchor is not None:
                        torch.autograd.backward(
                            [shared_feat, l_anchor],
                            [fused_g.to(shared_feat.dtype), torch.tensor(nyu_anchor_weight, device=device, dtype=l_anchor.dtype)],
                        )
                    else:
                        shared_feat.backward(fused_g.to(shared_feat.dtype))
                else:
                    pyr_d = [p.detach().requires_grad_(True) for p in pyr]
                    fused_gs = [torch.zeros_like(p, dtype=torch.float32) for p in pyr]
                    task_specs = (
                        ("seg", seg_loss, t_seg),
                        ("depth", depth_loss, t_dep),
                        ("normal", normal_loss, t_nrm),
                    )
                    l_vals = {}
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

                    tensors_bwd = list(pyr)
                    grads_bwd = [fg.to(p.dtype) for p, fg in zip(pyr, fused_gs)]
                    if l_anchor is not None:
                        tensors_bwd.append(l_anchor)
                        grads_bwd.append(torch.tensor(nyu_anchor_weight, device=device, dtype=l_anchor.dtype))
                    torch.autograd.backward(tensors_bwd, grads_bwd)

                # Optional general-domain unlabeled feature replay (preserves out-of-domain ZS!)
                if (
                    replay_weight > 0.0
                    and n_replay >= batch_size
                    and (global_step % replay_every == 0)
                    and anchor_proj is not None
                    and replay_imgs_cpu is not None
                    and replay_embs_gpu is not None
                ):
                    r_idx = torch.randint(0, n_replay, (batch_size,))
                    r_imgs = replay_imgs_cpu[r_idx].to(device, non_blocking=True).float() / 255.0
                    r_tgt = replay_embs_gpu[r_idx.to(device)]
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp_joint):
                        # Use uncompiled model.backbone for replay shape (384x384) to avoid recompilation overhead
                        r_sum = model.backbone.forward_backbone(r_imgs, return_pyramid=False)["summary"]
                        r_pred = anchor_proj.project_to_hypersphere(r_sum)
                        cos_r = (r_pred * r_tgt).sum(dim=-1).mean()
                        l_rep = replay_weight * (1.0 - cos_r)
                    l_rep.backward()
                    last_replay_cos = float(cos_r.detach().item())

                torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
                torch.nn.utils.clip_grad_norm_(bb_params, 2.0)
                optimizer.step()

                l_seg = torch.tensor(l_vals["seg"])
                l_dep = torch.tensor(l_vals["depth"])
                l_nrm = torch.tensor(l_vals["normal"])

            scheduler.step()
            global_step += 1
            if ep >= 7:
                steady_steps += 1
            ep_losses["seg"] += float(l_seg.item())
            ep_losses["depth"] += float(l_dep.item())
            ep_losses["normal"] += float(l_nrm.item())

        if ep in (1, 10, 30, epochs):
            extra = ""
            if nyu_anchor_weight > 0:
                extra += f" nyu_cos={last_anchor_cos:.4f}"
            if replay_weight > 0:
                extra += f" rep_cos={last_replay_cos:.4f}"
            print(
                f"  [{arm_name}] ep {ep:02d}/{epochs} "
                f"seg={ep_losses['seg']/steps_per_ep:.3f} "
                f"dep={ep_losses['depth']/steps_per_ep:.3f} "
                f"nrm={ep_losses['normal']/steps_per_ep:.3f}{extra} "
                f"({time.time()-t_start:.1f}s)",
                flush=True,
            )

    torch.cuda.synchronize()
    total_elapsed = time.time() - t_start
    steady_ms_per_step = (
        (time.time() - t_after_warmup_compile) * 1000.0 / max(1, steady_steps)
        if t_after_warmup_compile is not None
        else 0.0
    )

    # Strict last.pt evaluation on 654 NYUv2 test images
    model.eval()
    tracker = NYUv2MetricTracker(num_classes=13)
    with torch.no_grad():
        for start in range(0, test_bank.n, batch_size):
            idx = torch.arange(start, min(start + batch_size, test_bank.n), device=device)
            b = test_bank.sample_batch(idx, augment=False)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                p_seg, p_dep, p_nrm = model(b["image"])
            tracker.update_seg(p_seg, b["seg"])
            tracker.update_depth(p_dep, b["depth"])
            tracker.update_normal(p_nrm, b["normal"])

    metrics = tracker.compute()
    metrics["elapsed_sec"] = round(total_elapsed, 1)
    metrics["steady_ms_per_step"] = round(steady_ms_per_step, 2)
    if nyu_anchor_weight > 0:
        metrics["final_nyu_anchor_cos"] = round(last_anchor_cos, 4)
    if replay_weight > 0:
        metrics["final_replay_anchor_cos"] = round(last_replay_cos, 4)

    print(f"  >>> [{arm_name}] TEST: {metrics}", flush=True)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_obj = {
            "arm_name": arm_name,
            "shared_neck": shared_neck,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "backbone_state_dict": {k: v.cpu() for k, v in model.backbone.state_dict().items()},
            "metrics": metrics,
        }
        torch.save(save_obj, out_dir / "last.pt")

    return {"metrics": metrics, "model": model}
