<div align="center">

# AM-RADIO + 精确 PHI-S 多任务视觉感知（`am-radio-phis-mtl`）

**基于 [AM-RADIO](https://arxiv.org/abs/2312.06709) 与精确 [PHI-S](https://arxiv.org/abs/2410.01680) 的多教师表征聚合蒸馏代码库，以单一 `ConvNeXt-Tiny` 主干实现 6 项视觉感知能力统一。**

[English](README.md) | **简体中文**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](requirements.txt)

</div>

---

![单帧 6 任务真实前向推理输出](figures/v3_p7_final_6task_showcase.jpg)
*`384×512` 实景单帧推理（从左至右）：输入 RGB · 80 类物体检测 · 13 类语义分割 · 单目米制深度 · 3D 表面法线 · 冻结 `P2–P4` 人脸 5 点 + 级联 `RTMPose-s` 17 点姿态。*

---

## 系统概览

系统采用两阶段训练范式：
1. **Stage 1（无标注离线表征预蒸馏）**：将 5 个冻结视觉大模型（`SigLIP-SO400M`、`DINOv2-Large`、`Depth-Anything-V2-Large`、`SAM2.1-Hiera-Large`、`DSINE`，合计 `1,357.4M`）的跨尺度表征经精确 **[PHI-S](https://arxiv.org/abs/2410.01680)** 正交方差标准化（实现见 [`v1_code/phis.py`](v1_code/phis.py)，将 `49,877×` 原始方差跨度压缩至单位方差 `1.0`，余弦误差 `≤ 1.25e-6`，3 教师跨教师梯度倍比 `981× → 1.63×–2.07×`，5 教师 `ConvNeXt-Tiny` 为 `4.01×`）后聚合至轻量级 `ConvNeXt-Tiny`（`28.86M`）主干；训练结束后丢弃全部空间适配器，推理零额外开销。
2. **Stage 2（下游多任务微调与冻结扩展）**：在 `384×512` 输入分辨率下，通过量级匹配单次反向梯度平衡与法线物理独立解码分支（在 `288×384` 三稠密对照中，合并入单一 128 维 Neck 会使法线误差由 `18.21°` 退化至 `22.16°`、`+3.95°`），以单次主干前向同步输出 80 类物体检测、13 类语义分割、单目米制深度与 3D 表面法线；随后 **100% 冻结主干**直挂 stride-4（`P2–P4`）人脸 5 关键点头，并级联轻量 17 关键点人体姿态旁路（`RTMPose`，GAU/SimCC 头部锁定 FP32），前 4 项基础任务严格零遗忘。

![两阶段架构与六能力边界总览](figures/architecture_v2_overview_zh.svg)

---

## 推荐部署配置与实测指标

全员算力统一按 **`2×MACs`** 统计，以下为 `384×512` 主工作分辨率、`N=4` 人场景的实测汇总（完整口径见 [METRICS.md](METRICS.md)，明细底账见 [STATUS.md](STATUS.md)）：

| 部署配置 | 系统结构 | 总参数 / 总算力 (`N=4`) | 核心评测结果（冻结主干扩展，前 4 项零退化） |
|---|---|---|---|
| **配置 A（精度优先 · 5+1）** | 四合一共享模型 + 冻结 `P2–P4` 人脸 5 点头 + `RTMPose-s` / `-t` | `38.07M / 106.68G` (`-s`)<br>`35.93M / 104.10G` (`-t`) | COCO Det `AP 36.35`（`person AP 46.08`）· NYUv2 Seg `mIoU 63.86%` · Depth `AbsRel 0.1194`（`δ1 0.8733`）· Normal `Mean 18.27°` · WIDER Face `Easy/Med/Hard AP 92.87 / 91.01 / 75.18` · COCO Pose `AP 67.06` (`-s`) / `62.55` (`-t`) |
| **配置 B（低算力 · 4+2）** | 四合一共享模型 + `YuNet`（`640×640`）+ `RTMPose-t` | `35.14M / 89.40G`<br>（L4 E2E `~29–30 ms`*） | 前 4 项同上 · WIDER Face `Indoor ≥32px AP 87.15` · COCO Pose `AP 62.55` |

*\*NVIDIA L4 延迟基于 V0 全 FP16 实测（`N=4` 为 `29.12 ms`）加 `RTMPose` GAU/SimCC 头部回退 FP32 的估算增量（`< 1 ms`）。*

---

## 快速安装与离线自检

```bash
git clone https://github.com/GaohuiXu/am-radio-phis-mtl.git
cd am-radio-phis-mtl

# 1. 先按 nvidia-smi CUDA 版本安装匹配的 PyTorch >= 2.5（按需换为 cu124/cu126/cu128）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python3 -c "import torch; assert torch.cuda.is_available(), torch.__version__"

# 2. 安装其余项目依赖
pip install -r requirements.txt
export PYTHONPATH="$PWD/v1_code:$PWD:${PYTHONPATH:-}"

# 3. 离线零 GPU 模块自检（验证轻量检测头与 ConvNeXt LoRA 静态合并，不触发网络下载）
python3 v2_code/det_head.py
python3 v2_code/convnext_lora.py
```

运行特征抽取或训练前，请按 [PATHS.md](PATHS.md) 将 Conda/Pip 与运行时缓存重定向至数据盘（全仓下载逻辑已自动支持 `HF_ENDPOINT` 镜像与可选 `DSINE_HUB_DIR` / `DSINE_CKPT` / `GITHUB_RAW_MIRROR` 离线预置）。如需在自有无标注图像上生成 Stage 1 特征缓存并自动拟合精确 `phis_stats_5t.pt`：

```bash
python3 v1_code/extract_phase1_cache.py \
  --image-dir /path/to/unlabeled_images \
  --cache-dir /path/to/stage1_cache \
  --num-shards 0
```

完整的单帧 6 任务 Python 推理示例与 Stage 1 → Stage 2 全链路训练命令见[代码与产线交接手册](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E4%BB%A3%E7%A0%81%E4%B8%8E%E4%BA%A7%E7%BA%BF%E4%BA%A4%E6%8E%A5%E6%89%8B%E5%86%8C.md)。

---

## 文档导航

| 需求 | 入口文档 |
|---|---|
| 查看模型架构原理、单变量消融结论与商用合规清单 | [技术与验收报告](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E6%8A%80%E6%9C%AF%E4%B8%8E%E9%AA%8C%E6%94%B6%E6%8A%A5%E5%91%8A.md) · [交互式汇报 HTML](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E7%BB%93%E9%A1%B9%E6%B1%87%E6%8A%A5.html) · [STATUS.md](STATUS.md) |
| 获取权重清单、配置服务器缓存路径与特征缓存格式 | [PATHS.md](PATHS.md) |
| 运行单帧 6 能力推理、使用自有数据集抽取特征、复现训练与导出部署 | [代码与产线交接手册](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E4%BB%A3%E7%A0%81%E4%B8%8E%E4%BA%A7%E7%BA%BF%E4%BA%A4%E6%8E%A5%E6%89%8B%E5%86%8C.md) |
| 查阅代码模块索引、工程约束、待办事项与 AI 编程助手规范 | [AGENTS.md](AGENTS.md)（Claude Code 同步入口：[CLAUDE.md](CLAUDE.md)） |
| 查阅评测口径、设计决策记录与相关文献核验 | [METRICS.md](METRICS.md) · [DECISIONS.md](DECISIONS.md) · [RELATED.md](RELATED.md) |

---

## 许可与合规提示

- **源码许可**：本仓库原创源码采用 [Apache License 2.0](LICENSE) 开源。
- **研究权重与上游数据边界**：研发阶段产出的参考 `.pt` 权重上游包含非商用深度教师（`Depth-Anything-V2-Large`，CC BY-NC）、`DSINE`（非商用学术许可 Imperial College DSINE License，公开权重亦含 ScanNet/NYUv2 非商用数据）及学术数据集（`NYUv2`、`WIDER FACE`、`CelebA`）。商用生产须替换为 Apache-2.0 教师（如 `Depth-Anything-V2-Small`，按需替换或移除 `DSINE`）、核验或重训 `RTMPose`（`body7`）权重，并使用自有合规数据重训。外部参照模型 `SCRFD-500M-KPS` 仅限离线评测对比，不可进入生产环境。完整清单见[技术与验收报告 §8.1](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E6%8A%80%E6%9C%AF%E4%B8%8E%E9%AA%8C%E6%94%B6%E6%8A%A5%E5%91%8A.md)。

---

## 参考文献与技术说明

- **AM-RADIO** — M. Ranzinger, G. Heinrich, J. Kautz, P. Molchanov. *AM-RADIO: Agglomerative Vision Foundation Model — Reduce All Domains Into One*. CVPR 2024. [[arXiv:2312.06709](https://arxiv.org/abs/2312.06709)] [[官方仓库 NVlabs/RADIO](https://github.com/NVlabs/RADIO)]
- **PHI-S** — M. Ranzinger, J. Barker, G. Heinrich, P. Molchanov, B. Catanzaro, A. Tao. *PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation*. 2024. [[arXiv:2410.01680](https://arxiv.org/abs/2410.01680)] [[本仓精确实现 `v1_code/phis.py`](v1_code/phis.py)]
- **RADIOv2.5** — NVIDIA Research. *RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models*. CVPR 2025. [[arXiv:2412.07679](https://arxiv.org/abs/2412.07679)]
- **仓内技术路线与文献核验** — [RELATED.md](RELATED.md) · [RADIO + PHI-S 技术路线详解 HTML](design/2026-11-23_RADIO_PHI-S_%E6%8A%80%E6%9C%AF%E8%B7%AF%E7%BA%BF%E8%AF%A6%E8%A7%A3.html)
