"""
Phase 2 Multi-Teacher Representation Agglomeration Model (RADIOv2.5 + PHI-S -> ViT-Small / Hybrid).

Upgrades Stage 1 (`student_radio.py`) with:
  - `TEACHER_PRESETS`: single-variable causal ablation presets from 3T@24 -> 3T@48+mid -> 4T(+SAM2.1 / +DSINE) -> 5T(+Hybrid):
      * v1_1_3t_24      : siglip_sum, siglip_pat, dino_cls, dino_pat, dav2_pat (dav2_pool_size=24)
      * v1_2a_3t_hr_mid : + dav2_pool_size=48 + dino_mid (student intermediate block 7)
      * v1_2b_4t_sam    : + sam_pat [48,48,256]
      * v1_2c_4t_dsine  : + dsine_pat [48,48,64] + dsine_nrm [48,48,3] (direct unit normal cosine head)
      * v1_2d_5t_all    : ALL 8 PHI-S streams + dsine_nrm
      * v1_4a_hybrid_5t : ALL 8 PHI-S streams + dsine_nrm with external Hybrid CNN-ViT backbone injected
  - `RADIOStage1ModelV2`: supports optional `backbone=None`, `use_mid_layer`, `use_dsine_nrm`,
    per-feature `MLPAdaptor`, and 3-channel normal head (`1 - cos(normalize(pred), normalize(dsine_nrm))`).
  - `compute_stage1_losses_v2`: equal teacher-group weighting (`1 / num_active_teachers`),
    GPU `PHISParams.forward` on dequantized targets, and `0.7*Cosine + 0.3*SmoothL1` dual loss.
  - `save_stage1_v2_ckpt`: preserves 100% compatibility with v1 / Phase 0 Stage-2 loaders.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from phis import PHISParams
from student_radio import MLPAdaptor, RADIOViTSmall


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


FEATURE_SPECS_V2: Dict[str, Dict[str, Any]] = {
    "siglip_sum": {"dim": 1152, "kind": "summary",        "teacher": "siglip", "use_phis": True,  "hw": None,     "storage": "fp16"},
    "siglip_pat": {"dim": 1152, "kind": "spatial",        "teacher": "siglip", "use_phis": True,  "hw": (27, 27), "storage": "int8"},
    "dino_cls":   {"dim": 1024, "kind": "summary",        "teacher": "dinov2", "use_phis": True,  "hw": None,     "storage": "fp16"},
    "dino_pat":   {"dim": 1024, "kind": "spatial",        "teacher": "dinov2", "use_phis": True,  "hw": (37, 37), "storage": "int8"},
    "dino_mid":   {"dim": 1024, "kind": "mid_spatial",    "teacher": "dinov2", "use_phis": True,  "hw": (37, 37), "storage": "int8"},
    "dav2_pat":   {"dim": 256,  "kind": "spatial",        "teacher": "dav2",   "use_phis": True,  "hw": (48, 48), "storage": "int8"},
    "sam_pat":    {"dim": 256,  "kind": "spatial",        "teacher": "sam2",   "use_phis": True,  "hw": (48, 48), "storage": "int8"},
    "dsine_pat":  {"dim": 64,   "kind": "spatial",        "teacher": "dsine",  "use_phis": True,  "hw": (48, 48), "storage": "int8"},
    "dsine_nrm":  {"dim": 3,    "kind": "spatial_normal", "teacher": "dsine",  "use_phis": False, "hw": (48, 48), "storage": "fp16"},
}


TEACHER_PRESETS: Dict[str, Dict[str, Any]] = {
    "v1_1_3t_24": {
        "phis_keys": ("siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dav2_pat"),
        "raw_keys": (),
        "dav2_pool_size": 24,
        "use_mid_layer": False,
        "use_dsine_nrm": False,
        "teachers": ("siglip", "dinov2", "dav2"),
        "is_hybrid": False,
        "description": "3-teacher baseline @ 24x24 DA-V2 on 60k shards (isolates 6k->60k data scale vs v1)",
    },
    "v1_2a_3t_hr_mid": {
        "phis_keys": ("siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dino_mid", "dav2_pat"),
        "raw_keys": (),
        "dav2_pool_size": 48,
        "use_mid_layer": True,
        "use_dsine_nrm": False,
        "teachers": ("siglip", "dinov2", "dav2"),
        "is_hybrid": False,
        "description": "3-teacher + high-res 48x48 DA-V2 + intermediate block-7 dino_mid alignment",
    },
    "v1_2b_4t_sam": {
        "phis_keys": ("siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dino_mid", "dav2_pat", "sam_pat"),
        "raw_keys": (),
        "dav2_pool_size": 48,
        "use_mid_layer": True,
        "use_dsine_nrm": False,
        "teachers": ("siglip", "dinov2", "dav2", "sam2"),
        "is_hybrid": False,
        "description": "v1_2a_3t_hr_mid + SAM2.1-Hiera-Large 48x48 boundary features (4 teachers)",
    },
    "v1_2c_4t_dsine": {
        "phis_keys": ("siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dino_mid", "dav2_pat", "dsine_pat"),
        "raw_keys": ("dsine_nrm",),
        "dav2_pool_size": 48,
        "use_mid_layer": True,
        "use_dsine_nrm": True,
        "teachers": ("siglip", "dinov2", "dav2", "dsine"),
        "is_hybrid": False,
        "description": "v1_2a_3t_hr_mid + DSINE 48x48x64 PHI-S + direct 3D unit normal cosine head (4 teachers)",
    },
    "v1_2d_5t_all": {
        "phis_keys": ("siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dino_mid", "dav2_pat", "sam_pat", "dsine_pat"),
        "raw_keys": ("dsine_nrm",),
        "dav2_pool_size": 48,
        "use_mid_layer": True,
        "use_dsine_nrm": True,
        "teachers": ("siglip", "dinov2", "dav2", "sam2", "dsine"),
        "is_hybrid": False,
        "description": "All 5 heterogeneous teachers (all 8 PHI-S streams + direct dsine_nrm)",
    },
    "v1_4a_hybrid_3t": {
        "phis_keys": ("siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dino_mid", "dav2_pat"),
        "raw_keys": (),
        "dav2_pool_size": 48,
        "use_mid_layer": True,
        "use_dsine_nrm": False,
        "teachers": ("siglip", "dinov2", "dav2"),
        "is_hybrid": True,
        "description": "3-teacher high-res + mid-layer (v1_2a recipe) into edge-friendly Hybrid CNN-ViT student backbone",
    },
    "v1_4a_hybrid_5t": {
        "phis_keys": ("siglip_sum", "siglip_pat", "dino_cls", "dino_pat", "dino_mid", "dav2_pat", "sam_pat", "dsine_pat"),
        "raw_keys": ("dsine_nrm",),
        "dav2_pool_size": 48,
        "use_mid_layer": True,
        "use_dsine_nrm": True,
        "teachers": ("siglip", "dinov2", "dav2", "sam2", "dsine"),
        "is_hybrid": True,
        "description": "All 5 teachers into edge-friendly Hybrid CNN-ViT student backbone",
    },
}


def get_preset_config(preset: str) -> Dict[str, Any]:
    """Return a deep-enough copy of a preset configuration with resolved active_keys."""
    if preset not in TEACHER_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available: {list(TEACHER_PRESETS.keys())}")
    cfg = dict(TEACHER_PRESETS[preset])
    cfg["active_keys"] = tuple(cfg["phis_keys"]) + tuple(cfg["raw_keys"])
    return cfg


def build_preset_feature_specs(
    preset: str,
    dav2_pool_size: Optional[int] = None,
    use_mid_layer: Optional[bool] = None,
    use_dsine_nrm: Optional[bool] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Build per-feature specs and effective preset flags for `RADIOStage1ModelV2`."""
    cfg = get_preset_config(preset)
    eff_dav2 = int(dav2_pool_size if dav2_pool_size is not None else cfg["dav2_pool_size"])
    eff_mid = bool(use_mid_layer if use_mid_layer is not None else cfg["use_mid_layer"])
    eff_nrm = bool(use_dsine_nrm if use_dsine_nrm is not None else cfg["use_dsine_nrm"])

    keys = list(cfg["phis_keys"])
    if not eff_mid and "dino_mid" in keys:
        keys.remove("dino_mid")
    if eff_mid and "dino_mid" not in keys:
        keys.append("dino_mid")
    if eff_nrm:
        keys.append("dsine_nrm")

    specs: Dict[str, Dict[str, Any]] = {}
    for k in keys:
        if k not in FEATURE_SPECS_V2:
            raise KeyError(f"Unknown feature key '{k}'")
        sp = dict(FEATURE_SPECS_V2[k])
        if k == "dav2_pat":
            sp["hw"] = (eff_dav2, eff_dav2)
        specs[k] = sp

    cfg["dav2_pool_size"] = eff_dav2
    cfg["use_mid_layer"] = eff_mid
    cfg["use_dsine_nrm"] = eff_nrm
    cfg["active_keys"] = tuple(keys)
    return specs, cfg


def get_required_pickle_keys(presets: List[str] | Tuple[str, ...]) -> Tuple[str, ...]:
    """Return sorted tuple of cache_v2 .pkl dict keys required by the union of presets."""
    kept = {"jpg", "meta"}
    for p in presets:
        cfg = get_preset_config(p)
        for k in cfg["active_keys"]:
            spec = FEATURE_SPECS_V2[k]
            if spec["storage"] == "fp16":
                kept.add(k)
            else:
                kept.add(f"{k}_q")
                kept.add(f"{k}_s")
    return tuple(sorted(kept))


class RADIOStage1ModelV2(nn.Module):
    """
    Upgraded Stage-1 Student + Per-Feature Adaptors supporting:
      - Optional external `backbone` injection (defaults to `RADIOViTSmall`)
      - Student intermediate layer tapping (`block 7` for ViT-Small, or `out["mid_spatial"]` for Hybrid)
      - Direct 3-channel unit normal head (`dsine_nrm`, without PHI-S transform)
      - Clean `torch.compile`-friendly `forward(images_01, target_shapes=None)`
    """

    def __init__(
        self,
        preset: str = "v1_2d_5t_all",
        backbone: Optional[nn.Module] = None,
        pretrained: bool = True,
        drop_path_rate: float = 0.05,
        hidden_dim: int = 1024,
        feature_specs: Optional[Dict[str, Dict[str, Any]]] = None,
        use_mid_layer: Optional[bool] = None,
        use_dsine_nrm: Optional[bool] = None,
        dav2_pool_size: Optional[int] = None,
        arch_name: Optional[str] = None,
    ):
        super().__init__()
        self.preset = preset
        specs_built, cfg = build_preset_feature_specs(
            preset,
            dav2_pool_size=dav2_pool_size,
            use_mid_layer=use_mid_layer,
            use_dsine_nrm=use_dsine_nrm,
        )
        self.feature_specs = feature_specs if feature_specs is not None else specs_built
        self.use_mid_layer = bool(use_mid_layer if use_mid_layer is not None else cfg["use_mid_layer"])
        self.use_dsine_nrm = bool(use_dsine_nrm if use_dsine_nrm is not None else cfg["use_dsine_nrm"])
        self.dav2_pool_size = int(dav2_pool_size if dav2_pool_size is not None else cfg["dav2_pool_size"])
        self.teachers = tuple(cfg["teachers"])

        if backbone is None:
            self.student: nn.Module = RADIOViTSmall(pretrained=pretrained, drop_path_rate=drop_path_rate)
            self.arch_name = arch_name or "vit_small_patch16_224"
        else:
            self.student = backbone
            self.arch_name = arch_name or getattr(backbone, "arch", getattr(backbone, "arch_name", type(backbone).__name__))

        self.in_dim = int(getattr(self.student, "embed_dim", 384))
        self.mid_dim = int(getattr(self.student, "mid_dim", self.in_dim))

        # Registered buffers for CUDAGraph / torch.compile safe ImageNet normalization
        self.register_buffer(
            "_img_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_img_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.adaptors = nn.ModuleDict()
        self._default_hw: Dict[str, Optional[Tuple[int, int]]] = {}
        for key, spec in self.feature_specs.items():
            feat_in = self.mid_dim if spec["kind"] == "mid_spatial" else self.in_dim
            out_dim = int(spec["dim"])
            h_dim = min(hidden_dim, max(feat_in, out_dim))
            self.adaptors[key] = MLPAdaptor(in_dim=feat_in, out_dim=out_dim, hidden_dim=h_dim)
            self._default_hw[key] = spec.get("hw")

    def _extract_student_features(self, images_01: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract `summary`, `spatial`, and optionally `mid_spatial` cleanly."""
        if isinstance(self.student, RADIOViTSmall):
            if not self.use_mid_layer:
                out = self.student.forward_backbone(images_01, return_pyramid=False)
                return {"summary": out["summary"], "spatial": out["spatial"]}

            x = (images_01 - self._img_mean.to(dtype=images_01.dtype)) / self._img_std.to(dtype=images_01.dtype)
            feats = self.student.backbone.get_intermediate_layers(
                x,
                n=(7, 11),
                reshape=True,
                return_prefix_tokens=True,
                norm=True,
            )
            mid_spatial = feats[0][0]
            last_spatial, last_prefix = feats[1]
            summary = last_prefix[:, 0]
            return {"summary": summary, "spatial": last_spatial, "mid_spatial": mid_spatial}

        # External / Hybrid backbone path (e.g., RADIOHybridStudent)
        out = self.student.forward_backbone(images_01, return_pyramid=False)
        if self.use_mid_layer and "mid_spatial" not in out:
            out = self.student.forward_backbone(images_01, return_pyramid=True)
            if "mid_spatial" not in out:
                if "pyramid" in out and len(out["pyramid"]) >= 3:
                    out["mid_spatial"] = out["pyramid"][2]
                else:
                    out["mid_spatial"] = out["spatial"]
        return out

    def forward(
        self,
        images_01: torch.Tensor,
        target_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    ) -> Dict[str, torch.Tensor]:
        feats = self._extract_student_features(images_01)
        summary = feats["summary"]
        spatial = feats["spatial"]
        mid_spatial = feats.get("mid_spatial")

        # Cache resized & channel-last grids by (source_name, H_t, W_t) to avoid duplicate interpolations
        grid_cache: Dict[Tuple[str, int, int], torch.Tensor] = {}
        preds: Dict[str, torch.Tensor] = {}

        for key, spec in self.feature_specs.items():
            if target_shapes is not None and key not in target_shapes:
                continue

            kind = spec["kind"]
            if kind == "summary":
                preds[key] = self.adaptors[key](summary)
                continue

            if target_shapes is not None:
                _, h_t, w_t, _ = target_shapes[key]
            else:
                hw = self._default_hw[key]
                assert hw is not None, f"Missing spatial hw for key={key}"
                h_t, w_t = hw

            src_name = "mid" if kind == "mid_spatial" else "fin"
            cache_k = (src_name, int(h_t), int(w_t))
            if cache_k not in grid_cache:
                src = mid_spatial if (kind == "mid_spatial" and mid_spatial is not None) else spatial
                if src.shape[-2:] != (h_t, w_t):
                    src = F.interpolate(src, size=(h_t, w_t), mode="bilinear", align_corners=False)
                grid_cache[cache_k] = src.permute(0, 2, 3, 1).contiguous()

            preds[key] = self.adaptors[key](grid_cache[cache_k])

        return preds


def compute_stage1_losses_v2(
    preds: Dict[str, torch.Tensor],
    raw_targets: Dict[str, torch.Tensor],
    phis_params: Optional[Dict[str, PHISParams]],
    loss_mode: str = "phis_dual",
    cos_beta: float = 0.7,
    smooth_l1_beta: float = 1.0,
    feature_weights: Optional[Dict[str, float]] = None,
    siglip_raw_anchor_weight: float = 0.5,
    compute_metrics: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, float]]:
    """
    Compute equal teacher-group weighted Stage-1 losses (`1 / num_active_teachers`).

    - For PHI-S streams (`use_phis=True`): transforms target on GPU via `PHISParams.forward(...)`
      and applies `cos_beta * (1 - cos) + (1 - cos_beta) * SmoothL1` (+ `0.5 * raw_cos` on `siglip_sum`).
    - For `dsine_nrm` (`use_phis=False`): direct 3D unit normal cosine loss
      `1 - cos(normalize(pred), normalize(dsine_nrm))` (NOT PHI-S transformed).
    - Within each active teacher group, feature weights are normalized to sum to 1.0 so
      teachers with multiple streams (e.g. DINOv2 with 3 streams) do not outweigh single-stream teachers.
    """
    default_weights = {
        "siglip_sum": 0.5,
        "siglip_pat": 0.5,
        "dino_cls": 0.34,
        "dino_pat": 0.33,
        "dino_mid": 0.33,
        "dav2_pat": 1.0,
        "sam_pat": 1.0,
        "dsine_pat": 0.5,
        "dsine_nrm": 0.5,
    }
    w_map = feature_weights if feature_weights is not None else default_weights

    group_weighted_sum: Dict[str, torch.Tensor] = {}
    group_weight_tot: Dict[str, float] = {}
    metrics: Dict[str, float] = {}

    for key, pred in preds.items():
        spec = FEATURE_SPECS_V2[key]
        tgt = raw_targets[key].float()
        pred_f = pred.float()

        if not spec["use_phis"]:
            # Direct 3D unit normal cosine head (no PHI-S transform)
            pred_n = F.normalize(pred_f, dim=-1, eps=1e-6)
            tgt_n = F.normalize(tgt, dim=-1, eps=1e-6)
            valid = tgt.norm(dim=-1) > 0.5
            cos_tok = (pred_n * tgt_n).sum(dim=-1).clamp(-1.0, 1.0)
            if bool(valid.any()):
                loss_k = (1.0 - cos_tok[valid]).mean()
            else:
                loss_k = (1.0 - cos_tok).mean()
            tgt_eff = tgt_n
        elif loss_mode == "phis_dual":
            if phis_params is None or key not in phis_params:
                raise KeyError(f"Missing PHISParams for '{key}'")
            tgt_eff = phis_params[key].forward(tgt)
            cos_loss = (1.0 - F.cosine_similarity(pred_f, tgt_eff, dim=-1)).mean()
            sl1_loss = F.smooth_l1_loss(pred_f, tgt_eff, beta=smooth_l1_beta)
            loss_k = cos_beta * cos_loss + (1.0 - cos_beta) * sl1_loss
            if key == "siglip_sum" and siglip_raw_anchor_weight > 0.0:
                pred_raw = phis_params[key].inverse(pred_f)
                raw_cos_loss = (1.0 - F.cosine_similarity(pred_raw, tgt, dim=-1)).mean()
                loss_k = loss_k + siglip_raw_anchor_weight * raw_cos_loss
        elif loss_mode == "raw_mse":
            tgt_eff = tgt
            loss_k = F.mse_loss(pred_f, tgt_eff)
        else:
            raise ValueError(f"Unknown loss_mode: {loss_mode}")

        if compute_metrics:
            with torch.no_grad():
                if not spec["use_phis"]:
                    cos_sim = (F.normalize(pred_f.detach(), dim=-1, eps=1e-6) * tgt_eff.detach()).sum(dim=-1).mean().item()
                else:
                    cos_sim = F.cosine_similarity(pred_f.detach(), tgt_eff.detach(), dim=-1).mean().item()
                mse_val = F.mse_loss(pred_f.detach(), tgt_eff.detach()).item()
                tgt_var = tgt_eff.detach().var().item() + 1e-8
                metrics[f"{key}_cos"] = float(cos_sim)
                metrics[f"{key}_r2"] = float(1.0 - mse_val / tgt_var)
                metrics[f"{key}_loss"] = float(loss_k.detach().item())

        t_group = spec["teacher"]
        wk = float(w_map.get(key, 1.0))
        if t_group not in group_weighted_sum:
            group_weighted_sum[t_group] = wk * loss_k
            group_weight_tot[t_group] = wk
        else:
            group_weighted_sum[t_group] = group_weighted_sum[t_group] + wk * loss_k
            group_weight_tot[t_group] += wk

    teacher_losses: Dict[str, torch.Tensor] = {
        t_g: group_weighted_sum[t_g] / max(1e-8, group_weight_tot[t_g])
        for t_g in group_weighted_sum
    }
    n_t = max(1, len(teacher_losses))
    total_loss = sum(teacher_losses.values()) / float(n_t)
    return total_loss, teacher_losses, metrics


def _select_shared_diag_params(student: nn.Module) -> List[torch.nn.Parameter]:
    """Pick shared late backbone parameters cleanly for both ViT-Small and Hybrid CNN-ViT."""
    if hasattr(student, "backbone") and hasattr(student.backbone, "blocks"):
        params = [
            p for n, p in student.named_parameters()
            if p.requires_grad and any(f"blocks.{i}." in n for i in (8, 9, 10, 11))
        ]
        if params:
            return params

    # Hybrid ConvNeXt / generic multi-stage backbone: select late shared stages (stage 2 & 3)
    stage_params = [
        p for n, p in student.named_parameters()
        if p.requires_grad and any(tag in n for tag in ("stages.2", "stages.3", "downsample_layers.2", "downsample_layers.3"))
    ]
    if stage_params:
        return stage_params

    return [p for p in student.parameters() if p.requires_grad]


def measure_teacher_backbone_grads_v2(
    model: RADIOStage1ModelV2,
    teacher_losses: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    Measure L2 gradient norm, max/min ratio, and pairwise cosines across all active teachers
    on the shared student backbone parameters.
    """
    raw_model = getattr(model, "_orig_mod", model)
    raw_student = getattr(raw_model.student, "_orig_mod", raw_model.student)
    shared_params = _select_shared_diag_params(raw_student)
    t_names = sorted(teacher_losses.keys())

    per_teacher_grads: Dict[str, Tuple[Optional[torch.Tensor], ...]] = {}
    for idx, t_name in enumerate(t_names):
        grads = torch.autograd.grad(
            teacher_losses[t_name],
            shared_params,
            retain_graph=(idx < len(t_names) - 1),
            allow_unused=True,
        )
        per_teacher_grads[t_name] = grads

    # Keep only params touched by at least one teacher so every flat vector has identical length
    active_indices = [
        i for i in range(len(shared_params))
        if any(per_teacher_grads[t][i] is not None for t in t_names)
    ]

    grad_vecs: Dict[str, torch.Tensor] = {}
    out: Dict[str, float] = {}
    for t_name in t_names:
        parts = []
        gs = per_teacher_grads[t_name]
        for i in active_indices:
            g = gs[i]
            if g is None:
                p = shared_params[i]
                parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
            else:
                parts.append(g.detach().float().reshape(-1))
        flat = torch.cat(parts) if parts else torch.zeros(1, dtype=torch.float32)
        grad_vecs[t_name] = flat
        out[f"grad_norm_{t_name}"] = float(flat.norm().item())

    norms = [out[f"grad_norm_{t}"] for t in t_names]
    out["grad_max_min_ratio"] = float(max(norms) / (min(norms) + 1e-12)) if norms else 0.0
    for i in range(len(t_names)):
        for j in range(i + 1, len(t_names)):
            t1, t2 = t_names[i], t_names[j]
            c = F.cosine_similarity(grad_vecs[t1].unsqueeze(0), grad_vecs[t2].unsqueeze(0)).item()
            out[f"grad_cos_{t1}_{t2}"] = float(c)
    return out


def _strip_compile_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    clean: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        nk = k.replace("_orig_mod.", "") if "_orig_mod." in k else k
        clean[nk] = v.detach().cpu() if isinstance(v, torch.Tensor) else v
    return clean


def save_stage1_v2_ckpt(
    ckpt_path: str | Path,
    model: RADIOStage1ModelV2,
    epoch: int,
    history: List[Dict[str, Any]],
    args_dict: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Save Stage-1 v2 checkpoint preserving 100% Stage-2 compatibility contract:
      - backbone_state_dict (loads strictly into RADIOViTSmall / RADIOHybridStudent)
      - siglip_sum_adaptor  (loads strictly into MLPAdaptor(384, 1152, hidden_dim=1024))
      - adaptors_state_dict (full ModuleDict across all active features)
      - preset, arch, epoch, history (+ optional args)
    """
    raw_model = getattr(model, "_orig_mod", model)
    raw_student = getattr(raw_model.student, "_orig_mod", raw_model.student)
    raw_adaptors = getattr(raw_model.adaptors, "_orig_mod", raw_model.adaptors)

    payload: Dict[str, Any] = {
        "backbone_state_dict": _strip_compile_prefix(raw_student.state_dict()),
        "siglip_sum_adaptor": _strip_compile_prefix(raw_adaptors["siglip_sum"].state_dict()),
        "adaptors_state_dict": _strip_compile_prefix(raw_adaptors.state_dict()),
        "preset": raw_model.preset,
        "arch": raw_model.arch_name,
        "epoch": int(epoch),
        "history": history,
    }
    if args_dict is not None:
        payload["args"] = args_dict

    out_p = Path(ckpt_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".pt.part")
    torch.save(payload, tmp_p)
    tmp_p.replace(out_p)
    return out_p
