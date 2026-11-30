"""
Targeted LoRA injection & lossless algebraic merge for timm ConvNeXt backbones.

Verified against `timm` `convnext_tiny.fb_in22k_ft_in1k_384` (`features_only=True`):
  - Module hierarchy uses `stages_{0..3}.blocks.{j}.mlp.fc1` and `mlp.fc2`
    (NOT `pwconv1`/`pwconv2`, which belong to ConvNeXt-official / torchvision).
  - Supports both `nn.Linear` (`use_conv_mlp=False`) and `1x1 nn.Conv2d`
    (`use_conv_mlp=True`) seamlessly.
  - Supports Full-Block LoRA (`stages=(0, 1, 2, 3)`) or stage-selective LoRA
    (e.g., `stages=(2, 3)` or `stages=(3,)`).
  - `merge_convnext_lora_()` folds `(alpha / r) * B @ A` directly into the
    original weight tensor and removes the LoRA wrapper -> 0.0 inference overhead.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_STAGE_MLP_RE = re.compile(r"(?:^|\.)stages_(\d+)\.blocks\.\d+\.mlp\.(fc1|fc2)$")
_STAGE_MLP_ALT_RE = re.compile(r"(?:^|\.)stages\.(\d+)\.blocks\.\d+\.mlp\.(fc1|fc2)$")


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around an existing frozen nn.Linear."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base)}")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Freeze base weights & bias strictly
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return out + delta

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Fold LoRA delta into a plain nn.Linear with zero inference overhead."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged.weight.copy_(self.base.weight.float() + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class LoRAConv1x1(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen 1x1 nn.Conv2d."""

    def __init__(
        self,
        base: nn.Conv2d,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base, nn.Conv2d) or tuple(base.kernel_size) != (1, 1):
            raise TypeError(f"Expected 1x1 nn.Conv2d, got {type(base)}")
        self.base = base
        self.in_channels = base.in_channels
        self.out_channels = base.out_channels
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_channels, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_channels, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        w_a = self.lora_A.view(self.rank, self.in_channels, 1, 1)
        w_b = self.lora_B.view(self.out_channels, self.rank, 1, 1)
        delta = F.conv2d(F.conv2d(self.drop(x), w_a), w_b) * self.scaling
        return out + delta

    @torch.no_grad()
    def merge_to_conv(self) -> nn.Conv2d:
        """Fold LoRA delta into a plain 1x1 nn.Conv2d."""
        merged = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=1,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            groups=self.base.groups,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = ((self.lora_B.float() @ self.lora_A.float()) * self.scaling).view(
            self.out_channels, self.in_channels, 1, 1
        )
        merged.weight.copy_(self.base.weight.float() + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _match_stage_mlp(name: str, allowed_stages: Sequence[int]) -> Optional[int]:
    m = _STAGE_MLP_RE.search(name) or _STAGE_MLP_ALT_RE.search(name)
    if m is None:
        return None
    stage_idx = int(m.group(1))
    return stage_idx if stage_idx in allowed_stages else None


def inject_convnext_lora(
    module: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    stages: Sequence[int] = (0, 1, 2, 3),
    freeze_non_lora: bool = True,
) -> List[str]:
    """
    Inject LoRA adapters into ConvNeXt `stages_{i}.blocks.*.mlp.fc1/fc2` layers.

    Args:
        module: RADIOHybridStudent or timm ConvNeXt FeatureListNet.
        rank: LoRA rank r (default 16).
        alpha: LoRA scaling alpha (default 32.0).
        dropout: Optional input dropout on the LoRA branch.
        stages: Tuple of stage indices to adapt (default all 4: (0,1,2,3)).
        freeze_non_lora: If True, freeze every parameter in `module` except LoRA A/B.

    Returns:
        List of adapted module dotted names.
    """
    if freeze_non_lora:
        for p in module.parameters():
            p.requires_grad_(False)

    targets: List[Tuple[str, nn.Module]] = []
    for name, sub in list(module.named_modules()):
        if isinstance(sub, (LoRALinear, LoRAConv1x1)):
            continue
        if _match_stage_mlp(name, stages) is not None:
            if isinstance(sub, nn.Linear) or (isinstance(sub, nn.Conv2d) and tuple(sub.kernel_size) == (1, 1)):
                targets.append((name, sub))

    if not targets:
        sample_names = [n for n, _ in list(module.named_modules())[:40]]
        raise RuntimeError(
            f"No ConvNeXt mlp.fc1/fc2 modules found for stages={stages}! "
            f"First 40 module names: {sample_names}"
        )

    adapted: List[str] = []
    for name, sub in targets:
        if isinstance(sub, nn.Linear):
            wrapped: nn.Module = LoRALinear(sub, rank=rank, alpha=alpha, dropout=dropout)
        else:
            wrapped = LoRAConv1x1(sub, rank=rank, alpha=alpha, dropout=dropout)
        _set_submodule(module, name, wrapped)
        adapted.append(name)

    return adapted


@torch.no_grad()
def merge_convnext_lora_(module: nn.Module) -> List[str]:
    """In-place merge all LoRALinear / LoRAConv1x1 wrappers back into plain layers."""
    merged_names: List[str] = []
    for name, sub in list(module.named_modules()):
        if isinstance(sub, LoRALinear):
            _set_submodule(module, name, sub.merge_to_linear())
            merged_names.append(name)
        elif isinstance(sub, LoRAConv1x1):
            _set_submodule(module, name, sub.merge_to_conv())
            merged_names.append(name)
    return merged_names


def count_lora_params(module: nn.Module) -> Dict[str, int | float]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    lora_only = sum(
        p.numel()
        for n, p in module.named_parameters()
        if ("lora_A" in n or "lora_B" in n)
    )
    return {
        "total_params": total,
        "trainable_params": trainable,
        "lora_params": lora_only,
        "lora_pct": round(100.0 * lora_only / max(1, total), 3),
    }


def run_lora_fp32_unit_test(
    arch: str = "convnext_tiny.fb_in22k_ft_in1k_384",
    rank: int = 16,
    alpha: float = 32.0,
    device: str = "cpu",
) -> Dict:
    """
    Self-contained FP32 unit test mandated by v2.0 Step 0 (V0-C):
      1. Verifies exact module matching on `timm` ConvNeXt-Tiny (`features_only=True`).
      2. Verifies zero-init identity (output diff == 0.0 immediately after injection).
      3. Runs 2 synthetic SGD steps -> verifies base weights have 0.0 drift while
         LoRA A/B update cleanly.
      4. Merges LoRA into plain layers -> asserts FP32 forward max_abs_diff < 1e-4
         and parameter count returns identically to un-adapted backbone.
    """
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _run_lora_fp32_unit_test_impl(arch=arch, rank=rank, alpha=alpha, device=device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _run_lora_fp32_unit_test_impl(
    arch: str = "convnext_tiny.fb_in22k_ft_in1k_384",
    rank: int = 16,
    alpha: float = 32.0,
    device: str = "cpu",
) -> Dict:
    import timm

    torch.manual_seed(42)
    base_model = timm.create_model(
        arch, pretrained=False, features_only=True, out_indices=(0, 1, 2, 3)
    ).to(device).float().eval()
    # timm ConvNeXt initializes layer_scale `gamma` to 1e-6 for scratch training;
    # set to 0.5 (pretrained magnitude) so synthetic steps produce large non-zero LoRA B updates.
    for m in base_model.modules():
        if hasattr(m, "gamma") and isinstance(m.gamma, nn.Parameter):
            m.gamma.data.fill_(0.5)

    orig_param_count = sum(p.numel() for p in base_model.parameters())
    base_snapshot = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    x = torch.randn(2, 3, 256, 320, device=device, dtype=torch.float32)
    with torch.no_grad():
        y_before = [t.clone() for t in base_model(x)]

    adapted_names = inject_convnext_lora(base_model, rank=rank, alpha=alpha, stages=(0, 1, 2, 3))
    stats = count_lora_params(base_model)

    # 1. Zero-init identity check
    with torch.no_grad():
        y_init = base_model(x)
    init_max_diff = max(float((a - b).abs().max().item()) for a, b in zip(y_before, y_init))
    assert init_max_diff < 1e-6, f"Zero-init identity violated: {init_max_diff}"

    # 2. Synthetic optimization steps: base weights must have 0.0 drift
    base_model.train()
    opt = torch.optim.AdamW([p for p in base_model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        outs = base_model(x)
        loss = sum(o.square().mean() for o in outs)
        loss.backward()
        opt.step()

    # Check base weight drift == 0.0
    max_base_drift = 0.0
    for k, ref_t in base_snapshot.items():
        cur_sd = base_model.state_dict()
        if k in cur_sd:
            cur_t = cur_sd[k]
        else:
            parts = k.rsplit(".", 1)
            alt_k = f"{parts[0]}.base.{parts[1]}"
            cur_t = cur_sd[alt_k]
        drift = float((cur_t - ref_t).abs().max().item())
        if drift > max_base_drift:
            max_base_drift = drift
    assert max_base_drift == 0.0, f"Frozen base weights drifted: {max_base_drift}"

    # 3. Ensure LoRA B actually moved (non-trivial merge test)
    lora_b_norm = sum(
        float(p.detach().norm().item())
        for n, p in base_model.named_parameters()
        if "lora_B" in n
    )
    assert lora_b_norm > 1e-6, f"LoRA B did not update during synthetic steps: {lora_b_norm}"

    # 4. Compare unmerged vs merged in strict IEEE-754 FP32 eval mode (TF32 disabled)
    base_model.eval()
    with torch.no_grad():
        y_unmerged = [t.clone() for t in base_model(x)]

    merged_model = copy.deepcopy(base_model).eval()
    merged_names = merge_convnext_lora_(merged_model)
    merged_param_count = sum(p.numel() for p in merged_model.parameters())
    assert merged_param_count == orig_param_count, (
        f"Merged param count {merged_param_count} != orig {orig_param_count}"
    )

    with torch.no_grad():
        y_merged = merged_model(x)
    merge_max_diff = max(float((a - b).abs().max().item()) for a, b in zip(y_unmerged, y_merged))
    assert merge_max_diff < 1e-4, f"FP32 merge equivalence failed: max_abs_diff={merge_max_diff}"

    return {
        "passed": True,
        "arch": arch,
        "rank": rank,
        "alpha": alpha,
        "num_adapted_layers": len(adapted_names),
        "sample_adapted_layers": adapted_names[:6],
        "num_merged_layers": len(merged_names),
        "orig_params": orig_param_count,
        "lora_params": stats["lora_params"],
        "lora_pct": stats["lora_pct"],
        "init_max_abs_diff": init_max_diff,
        "max_base_weight_drift": max_base_drift,
        "lora_b_norm_after_3_steps": round(lora_b_norm, 6),
        "fp32_merge_max_abs_diff": merge_max_diff,
        "ieee_fp32_tf32_disabled": True,
    }


if __name__ == "__main__":
    res = run_lora_fp32_unit_test(device="cuda" if torch.cuda.is_available() else "cpu")
    import json
    print(json.dumps(res, indent=2))
