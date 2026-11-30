<div align="center">

# AM-RADIO + Exact PHI-S Multi-Task Vision (`am-radio-phis-mtl`)

**End-to-end multi-teacher representation distillation ([AM-RADIO](https://arxiv.org/abs/2312.06709) + exact [PHI-S](https://arxiv.org/abs/2410.01680)) into a single `ConvNeXt-Tiny` backbone for unified 6-task visual perception.**

**English** | [简体中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](requirements.txt)

</div>

---

![Single-frame 6-task inference showcase](figures/v3_p7_final_6task_showcase.jpg)
*Real single-frame forward inference at `384×512` (left to right): Input RGB · 80-Class Object Detection · 13-Class Semantic Segmentation · Monocular Metric Depth · 3D Surface Normals · Frozen `P2–P4` Face 5-pt + Cascaded `RTMPose-s` 17-pt Pose.*

---

## Highlights

- **Exact [PHI-S](https://arxiv.org/abs/2410.01680) Multi-Teacher Alignment ([`v1_code/phis.py`](v1_code/phis.py))**: Uses PCA + Sylvester/Paley orthogonal Hadamard matrices (including exact $H_{1152} = H_{12} \otimes H_{12} \otimes H_8$ for `SigLIP`) to normalize a `49,877×` raw variance span across 5 frozen foundation teachers (`1,357.4M` params: `SigLIP-SO400M`, `DINOv2-Large`, `Depth-Anything-V2-Large`, `SAM2.1-Hiera-Large`, `DSINE`) with `≤ 1.25e-6` cosine distortion — cutting 3-teacher cross-teacher gradient ratios from `981×` down to `1.63×–2.07×` (`4.01×` on 5-teacher `ConvNeXt-Tiny`).
- **Single-Pass 4-in-1 `ConvNeXt-Tiny` Base (`31.76M / 85.96G @ 384×512`)**: Pre-distilled on 60k unlabeled indoor-weighted crops and jointly fine-tuned with scale-matched 1-backward GradNorm and a physically decoupled 3D surface-normal FPN branch (`18.21°` vs `22.16°`, `+3.95°` degradation on NYUv2 `@ 288×384` if merged into a single 128-ch shared neck). At `384×512`, reaches `97.8%` of single-task COCO detection (`36.35 AP`, `person AP 46.08`) while boosting NYUv2 segmentation by `+1.32 pp` (`63.86% mIoU`) and holding `18.27°` surface normals.
- **Zero-Forgetting 6-Task Architecture Boundary**:
  - **Face Detection + 5 Landmarks**: Attaching a lightweight stride-4 (`P2–P4`) face head to the **100% frozen** 4-in-1 backbone (`0.00%` base forgetting) reaches `92.87 / 91.01 / 75.18` on official WIDER FACE `val` at `384×512` (`+7.70 Hard` over `SCRFD-500M @ 640`, `+17.08 Hard` over `YuNet @ 640`).
  - **17-Keypoint Human Pose**: Reusing 4-in-1 person boxes with top-down `RTMPose-s / -t` reaches `67.06 / 62.55 AP` on official COCO keypoints `val2017` (`0.00%` forgetting), outperforming shared `ROIAlign` heads (`37.49 / 42.13 AP`) and `YOLO26s-pose` (`62.21 AP`, e2e), with an explicit FP32 guard for GAU/SimCC layers against ONNX FP16 underflow.

---

## Architecture Overview

![Two-stage AM-RADIO + Exact PHI-S architecture](figures/architecture_v2_overview.svg)

---

## Deployment Profiles & Benchmarks

All compute budgets are strictly measured as **`2×MACs`**. Results below are evaluated at the primary `384×512` resolution with `N=4` persons (full evaluation protocols in [METRICS.md](METRICS.md), complete run ledger in [STATUS.md](STATUS.md)):

| Profile | System Topology | Total Params / FLOPs (`N=4`) | Key Benchmark Metrics (`0.00%` Forgetting on Frozen Extensions) |
|---|---|---|---|
| **Profile A (Accuracy-First · 5+1)** | 4-in-1 Shared Base + Frozen `P2–P4` Face 5-pt Head + `RTMPose-s` / `-t` | `38.07M / 106.68G` (`-s`)<br>`35.93M / 104.10G` (`-t`) | COCO Det `AP 36.35` (`person AP 46.08`) · NYUv2 Seg `mIoU 63.86%` · Depth `AbsRel 0.1194` (`δ1 0.8733`) · Normal `Mean 18.27°` · WIDER Face `92.87 / 91.01 / 75.18` · COCO Pose `67.06` (`-s`) / `62.55` (`-t`) |
| **Profile B (Compact · 4+2)** | 4-in-1 Shared Base + `YuNet` (`640×640`) + `RTMPose-t` | `35.14M / 89.40G`<br>(L4 E2E `~29–30 ms`*) | Same 4 base tasks · WIDER Face `Indoor ≥32px AP 87.15` · COCO Pose `62.55` |

*\*NVIDIA L4 latency (`29.12 ms` at `N=4`) is measured in V0 full-FP16 benchmark + `< 1 ms` estimated overhead for the FP32 GAU/SimCC head guard.*

---

## Quick Start

```bash
git clone https://github.com/GaohuiXu/am-radio-phis-mtl.git
cd am-radio-phis-mtl

# 1. Install CUDA-matched PyTorch >= 2.5 first (adjust cu124/cu126/cu128 to match `nvidia-smi`)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python3 -c "import torch; assert torch.cuda.is_available(), torch.__version__"

# 2. Install remaining dependencies
pip install -r requirements.txt
export PYTHONPATH="$PWD/v1_code:$PWD:${PYTHONPATH:-}"

# 3. Offline zero-GPU module self-test (FCOS head + ConvNeXt LoRA static merge; no downloads)
python3 v2_code/det_head.py
python3 v2_code/convnext_lora.py
```

Before extracting features or training, redirect Conda/Pip and runtime cache directories (`CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TMPDIR`, etc.) to a data disk following [PATHS.md](PATHS.md) (all downloaders also honor `HF_ENDPOINT` and optional `DSINE_HUB_DIR` / `DSINE_CKPT` / `GITHUB_RAW_MIRROR` for restricted or offline networks). To build a Stage 1 feature cache and fit exact `phis_stats_5t.pt` on your own unlabeled images:

```bash
python3 v1_code/extract_phase1_cache.py \
  --image-dir /path/to/unlabeled_images \
  --cache-dir /path/to/stage1_cache \
  --num-shards 0
```

See the [Engineering Handover Runbook](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E4%BB%A3%E7%A0%81%E4%B8%8E%E4%BA%A7%E7%BA%BF%E4%BA%A4%E6%8E%A5%E6%89%8B%E5%86%8C.md) for the complete single-frame 6-task Python inference snippet and full Stage 1 → Stage 2 training commands.

---

## Documentation Index

| Need | Entry Point |
|---|---|
| Chinese overview & quick start | [README_ZH.md](README_ZH.md) |
| Single-frame 6-task inference, custom dataset extraction, training & export runbook | [Code & Pipeline Handover Manual (ZH)](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E4%BB%A3%E7%A0%81%E4%B8%8E%E4%BA%A7%E7%BA%BF%E4%BA%A4%E6%8E%A5%E6%89%8B%E5%86%8C.md) |
| Checkpoint inventory, Linux cache env vars & WebDataset cache schema | [PATHS.md](PATHS.md) |
| Code module index, engineering constraints, backlog & AI assistant rules | [AGENTS.md](AGENTS.md) · [CLAUDE.md](CLAUDE.md) |
| Full ablation report, interactive HTML deck, verified metrics & design decisions | [Technical Report (ZH)](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E6%8A%80%E6%9C%AF%E4%B8%8E%E9%AA%8C%E6%94%B6%E6%8A%A5%E5%91%8A.md) · [Interactive HTML Deck](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E7%BB%93%E9%A1%B9%E6%B1%87%E6%8A%A5.html) · [STATUS.md](STATUS.md) · [METRICS.md](METRICS.md) · [DECISIONS.md](DECISIONS.md) · [RELATED.md](RELATED.md) |

---

## License & Compliance

- **Codebase**: Original source code in this repository is released under the [Apache License 2.0](LICENSE).
- **Research Weights & Upstream Licenses**: Reference research checkpoints distill from `Depth-Anything-V2-Large` (CC BY-NC) and `DSINE` (Imperial College non-commercial academic license; public weights also trained with ScanNet/NYUv2 non-commercial data), and fine-tune on academic datasets (`NYUv2`, `WIDER FACE`, `CelebA`). For commercial production, switch to Apache-2.0 teachers (e.g., `Depth-Anything-V2-Small`, replacing/removing `DSINE` as required), verify or retrain `RTMPose` (`body7`) weights on compliant data, and retrain via `v1_code/extract_phase1_cache.py --image-dir <your-data>`. `SCRFD-500M-KPS` is strictly an offline evaluation reference and must not be shipped to production. See [Technical Report §8.1](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E6%8A%80%E6%9C%AF%E4%B8%8E%E9%AA%8C%E6%94%B6%E6%8A%A5%E5%91%8A.md) for the complete compliance matrix.

---

## References

- **AM-RADIO** — M. Ranzinger, G. Heinrich, J. Kautz, P. Molchanov. *AM-RADIO: Agglomerative Vision Foundation Model — Reduce All Domains Into One*. CVPR 2024. [[arXiv:2312.06709](https://arxiv.org/abs/2312.06709)] [[Official Code](https://github.com/NVlabs/RADIO)]
- **PHI-S** — M. Ranzinger, J. Barker, G. Heinrich, P. Molchanov, B. Catanzaro, A. Tao. *PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation*. 2024. [[arXiv:2410.01680](https://arxiv.org/abs/2410.01680)] [[Exact Implementation (`v1_code/phis.py`)](v1_code/phis.py)]
- **RADIOv2.5** — NVIDIA Research. *RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models*. CVPR 2025. [[arXiv:2412.07679](https://arxiv.org/abs/2412.07679)]
- **In-Repo Literature & Technical Notes** — [RELATED.md](RELATED.md) · [RADIO + PHI-S Technical Walkthrough (ZH HTML)](design/2026-11-23_RADIO_PHI-S_%E6%8A%80%E6%9C%AF%E8%B7%AF%E7%BA%BF%E8%AF%A6%E8%A7%A3.html)
