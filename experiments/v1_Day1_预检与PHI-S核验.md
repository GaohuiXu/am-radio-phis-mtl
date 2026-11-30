# v1 · Day 1 预检：三异构教师方差鸿沟、CKA 与 PHI-S 精确性核验

> 设计：[2026-11-23_v1_RADIO_ViTS_实验方案.md](../design/2026-11-23_v1_RADIO_ViTS_实验方案.md) · 交互路线图：[2026-11-23_RADIO_PHI-S_技术路线详解.html](../design/2026-11-23_RADIO_PHI-S_技术路线详解.html)
> 标记：【实测】在 Google Colab GPU 实测并保存于 `v1_runs/day1/day1_probe_report.json`；【论文事实】出自 PHI-S (`arXiv:2410.01680`) / AM-RADIO (`arXiv:2312.06709`)；【解释与判断】基于实测的推断。
> 状态：**已完成（2026-11-23）**。总计消耗 Google Colab `0.20 CU`（最终干净 FP16 探针仅耗 `0.05 CU`）。

---

## 1. 问题

在投入正式 Stage 1 算力前，用低成本（<0.5 CU）一次性核实 4 个前提：
1. 三异构大教师（`SigLIP-SO400M`、`DINOv2-Large`、`Depth-Anything-V2-Large`）与小参数学生（`ViT-Small`）能否在单卡显存内同时常驻做在线蒸馏，真实吞吐与 CU 费率是多少？
2. 三教师特征空间的真实激活方差差距有多大（检验 PHI-S 的必要性），两两 CKA 有多异构？
3. 我们基于 Sylvester 与 Paley 构造（含 $H_{1152} = H_{12} \otimes H_{12} \otimes H_8$）实现的精确 **PHI-S（Theorem 2.1）** 在真实特征上是否严格满足各向同性方差 = 1、余弦几何保真与无损逆变换？
4. Colab 环境下 HuggingFace 纯 Parquet 数据集（无遗留 `.py` 脚本）哪些可高速免障加载？

---

## 2. 设置

- **硬件与环境【实测】**：Google Colab `Tesla T4`（14.56 GB VRAM，实测费率 `1.15 CU/hr`；当日美西高峰时段 L4/A100 临时返回 HTTP 503），PyTorch `2.14.1+cu130`、`timm 1.0.31`、`transformers 5.22.1`，T4（sm_75）显式采用原生 `torch.float16`（Ampere+ 自动切换 `bfloat16`）。
- **教师模型（冻结，eval + no_grad）**：
  - `T1`：`google/siglip-so400m-patch14-384` Vision Tower（**428.23M**），384×384 输入，输出 `siglip_sum` `[B, 1152]` 与 `siglip_pat` `[B, 729, 1152]`（27×27）；
  - `T2`：`facebook/dinov2-large`（**304.37M**），336×336 输入，输出 `dino_cls` `[B, 1024]` 与 `dino_pat` `[B, 576, 1024]`（24×24）；
  - `T3`：`depth-anything/Depth-Anything-V2-Large-hf`（**335.32M**），336×336 输入，提取 DPT Neck 末端融合几何特征 `[B, 256, 192, 192]` 自适应池化至 `dav2_pat` `[B, 576, 256]`（24×24）。
- **学生模型**：`timm` `vit_small_patch16_224`（`dynamic_img_size=True`，**21.67M**，相对三教师合计 **1,067.92M** 压缩比 **49.3×**）。
- **诊断样本**：`tanganke/nyuv2` train 集前 128 张真实室内 RGB 图，batch=16。
- **脚本与原始产物**：`v1_code/phis.py`、`v1_code/day1_probe.py`、`v1_code/run_colab_job.sh`；结果保存于 `v1_runs/day1/day1_probe_report.json`。

---

## 3. 结果【实测】

### 3.1 模型参数、显存与吞吐
- **加载后常驻显存**（3 教师 FP16 + 学生 FP32）：**2.93 GB**；
- **前向峰值显存**（batch=16，3 教师 + 学生全前向）：**5.03 GB**（T4 14.56 GB 充裕，batch=32 亦无 OOM 风险）；
- **联合前向吞吐（T4 FP16）**：**5.79 imgs/s**。

### 3.2 三教师激活方差鸿沟与 PHI-S 精确性核验

> 另在 GPU 上完成极端合成自检（`dim ∈ {256, 768, 1024, 1152}`，97,000,000× 方差偏斜）：变换后全部通道方差落在 **`[0.99999988, 1.00000024]`**，余弦几何误差 `8.34e-7`。

在 128 张真实 NYUv2 图像上的实测：

| 教师与特征空间 | 维度 | 平均通道方差 $\varphi^2$ | 原始通道方差 `[min, max]` | 相对 `siglip_sum` 倍率 | PHI-S 余弦几何最大误差 | PHI-S 逆变换最大误差 |
|---|---:|---:|---|---:|---:|---:|
| `siglip_sum` | 1152 | `0.11247` | `[0.00980, 1.159]` | **1.0×** | `9.0e-7` | `1.0e-6` |
| `dino_cls` | 1024 | `1.73972` | `[0.01279, 5.023]` | **15.5×** | `7.0e-7` | `4.0e-6` |
| `dino_pat` | 1024 | `1.87022` | `[0.01868, 28.788]` | **16.6×** | `9.0e-7` | `7.0e-6` |
| `siglip_pat` | 1152 | `2.35143` | `[0.12881, 441.234]` | **20.9×** | `1.0e-6` | `3.1e-5` |
| `dav2_neck` | 256 | **`920.85315`** | `[16.7655, 29,988.41]` | **8,187.5×** | `1.2e-6` | `3.66e-4` |

### 3.3 两两线性 CKA（128 张真实 NYUv2 图像）

| 对比对 | 线性 CKA | 判读【解释与判断】 |
|---|---:|---|
| `siglip_pat ~ dav2_neck` | **0.0973** | 语义与 3D 几何空间几乎正交（真异构） |
| `siglip_sum ~ dav2_neck` | **0.1029** | 同上 |
| `dino_pat ~ dav2_neck` | **0.1407** | 虽同源 DINOv2，DA-V2 的 DPT Neck 已彻底特化为纯 3D 几何 |
| `dav2_neck ~ student_init` | **0.1326** | 初始 IN1k `ViT-Small` 几乎不含 3D 几何表征，蒸馏增益空间极大 |
| `siglip_sum ~ dino_cls` | **0.7955** | 开放语义与自监督结构互补重叠 |
| `dino_pat ~ student_init` | **0.8159** | 初始 IN1k ViT 具备基础语义结构先验 |

### 3.4 数据集 Parquet 可用性核查（Colab `datasets v4+`）
- **通过（纯 Parquet 高速加载）**：
  - `tanganke/nyuv2`：`train=795 / val=654`，`image (3,288,384) [0,1]`、`segmentation (288,384) int64 (-1..12)`、`depth (1,288,384) float32 (米，0 无效)`、`normal (3,288,384) float32 [-1,1]`；
  - `1aurent/ADE20K`（Stage 1 无标注通用+室内场景主力）；
  - `detection-datasets/coco`（Stage 1 无标注多样物体/动物/人场景补充）；
  - `timm/oxford-iiit-pet`（37 类细粒度零样本开放词表分类评测集）。
- **已排除（遗留 `.py` 脚本不再受 `datasets v4+` 支持）**：`zhoubolei/scene_parse_150`、`frgfm/imagenette`。

---

## 4. 结论与下一步

1. **核心科学验证成立【实测 + 解释与判断】**：三异构教师的激活方差相差高达 **8,187 倍**（峰值通道相差 **25,874 倍**），与 NVIDIA PHI-S 论文报告的现象高度一致；若不做分布平衡直接 MSE 蒸馏（E2），`Depth-Anything-V2` 将垄断 >99.5% 梯度。我们实现的精确 PHI-S（含 Paley $H_{1152}$）已将全部空间拉平且余弦保真误差 `< 1.2e-6`。
2. **三项工程避坑已即刻固化进代码**：
   - 修复 Paley Type-I Hadamard 首列符号（`H[1:, 0] = +1.0`），确保 $H_{12} / H_{20} / H_{1152}$ 严格正交（最大非对角误差 `0.0`）；
   - `transformers 5.22` 中 `Depth-Anything-V2` 的 `neck()` 需显式传 `patch_height, patch_width`；
   - T4（sm_75）必须按计算能力选原生 `float16`（不用模拟 `bf16`），且所有 `colab exec` 必须带 `--timeout 0`。
3. **下一步（Day 2）**：在 Colab 上启动 **E2（无 PHI-S 纯 MSE）vs E3（精确 PHI-S + Cosine/Smooth-L1 + 多分辨率）** 1,000 图 × 2 epoch 冒烟与真实骨干梯度比对照（~0.3–0.5 CU），核验后立即跑正式 Stage 1 与 Stage 2。

---

## 5. 复现命令与代码要点

```bash
bash v1_code/run_colab_job.sh day1_clean T4 /content/day1_out \
  v1_runs/day1 "python3 /content/day1_probe.py"
```

- `v1_code/phis.py`：支持 $2^k$、$12 \cdot 2^k$、$144 \cdot 2^k$（1152）、$20 \cdot 2^k$ 精确归一化 Hadamard 构造，流式 float64 协方差估计、`forward()` / `inverse()` 与 Theorem 2.1 自检。
- `v1_code/run_colab_job.sh`：自动申请 GPU → 上传脚本 → 执行 `--timeout 0` → 打包拉回本地产物 → `EXIT trap` 强制 `colab stop` 防止空烧 CU。
