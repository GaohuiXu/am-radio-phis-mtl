# 相关工作与一手核验事实（浓缩参考）

> 本文件汇总经一手源码、官方文档、arXiv/CVF 原文及 5 篇核心精读核验过的事实与数据边界，作为重新设计方案的唯一文献底座。

---

## 1. YOLO26 官方事实与限制

> 来源：arXiv:2606.03748（2026-06-02）、`ultralytics` main 源码（2026-10-19）及官方文档。

1. **"Unified" 的真实含义**：指同一套工程框架与训练管线，**不存在单权重多头同时输出多任务的官方模型**。论文只包含检测、实例分割、姿态、分类、OBB（及开放词表 YOLOE-26）；`semantic`（v8.4.52）与 `depth`（v8.4.104）为后续 release 补齐。
2. **头结构与兼容性**：
   - **Detect / Segment26 / Pose26**：**彻底移除 DFL**，采用 one-to-many + one-to-one NMS-free 双头（`nms=False` 走 o2o 直出），全部接骨干/neck 的 **16 / 19 / 22 层**（P3–P5）。其中 `Segment26` 是实例分割（框 + mask 系数 + 32 维 `Proto26`），`Pose26` 带 17 关键点与 RLE σ 分支。
   - **Depth**：接 16 / 19 / 22 层，FPN 式简化版 DPT 头（1×1 投影到 `c_mid=256` → 两次双线性 ×2 上采样相加 + Conv3×3 → 转置卷积 ×2 → `exp` 出 1/4 分辨率相对 log 深度）。**`c_mid=256` 不随档位缩放**（640 下固定约 28 GFLOPs，768 下 ~40–42 GFLOPs）。预训练约 2.19M 图，其中 ~58% 为 Depth Anything 3 在 ImageNet-1K 上的伪标签，NYU 为 zero-shot 评测。
   - **Semantic**：有两个完全不同版本——Cityscapes 版（19 类，**1024×2048**，算力是 640 det 的 4.3×）与 **ADE20K 版**（`yolo26*-sem-ade20k.pt`，150 类含地面/墙/楼梯，**640 输入**，neck 只接 P3 输出 1/8 分辨率，Conv3×3+1×1，n/s FLOPs 4.5/17.5 B，mIoU 38.8–51.5）。
   - **ReID**：只有跟踪用 ONNX 编码器（448 输入，2.8–32.7M），**无 `.pt` 与官方训练流程**。
3. **官方蒸馏能力边界（`ultralytics/nn/distill_model.py`）**：
   - `get_distill_layers()` 仅查找 `isinstance(m, Detect)`；接 `Depth` / `SemanticSegment` 会直接抛 `ValueError`；
   - 仅支持单教师同族同任务（score-weighted L2 特征对齐三输入层 + `1×1Conv→ReLU→1×1Conv` 投影头，`dis=6.0`），COCO 实测仅 **+0.5~1.1 AP**（e2e）。
4. **授权口径**：AGPL-3.0 + Enterprise 双轨，Ultralytics 官方页面主张 R&D 内部使用及蒸馏衍生模型亦需企业授权（商业项目若采用 YOLO 系需单独由法务确认授权，此处仅作算法讨论）。

---

## 2. 直接对口的文献脉络（多教师 → 多任务 / 知识融合）

| 工作 | 出处 | 核心设定与做法 | 关键实测与对我们的边界 |
|---|---|---|---|
| **MuST** | ICCV 2021, [arXiv:2108.11353](https://arxiv.org/abs/2108.11353) | 4 个单任务教师（分类/O365 检测/COCO 语义/MiDaS 深度）给 ImageNet/JFT 每图补齐全部伪标签 | 表 5 证明**每图补齐全任务伪标签 > 各自数据集带自有标签联合训练**（6 项下游全胜；若按数据集采样每 256 图仅 15 张有分割）。但纯伪标签学生本任务指标低于教师（O365 26.1→20.6 AP），且学生是 ResNet-152 非小模型 |
| **Knowledge Amalgamation (KA)** | AAAI/IJCAI/ICCV'19, CVPR'22/24 ([1811.02796](https://arxiv.org/abs/1811.02796), [1906.10546](https://arxiv.org/abs/1906.10546), [1908.07121](https://arxiv.org/abs/1908.07121), [2203.03187](https://arxiv.org/abs/2203.03187), [2410.21085](https://arxiv.org/abs/2410.21085)) | 2018 年起正式命名：**多个异构专家教师 → 一个轻量学生，无人工标注** | 提出 common feature learning、按预测一致性做 selective learning（`1908.07121`）、DETR 序列级融合（`2203.03187`）；但主流聚焦分类或同质分割，缺 det+seg+pose+depth 端侧实证 |
| **Student Becoming the Master** | CVPR 2019, [arXiv:1904.10167](https://arxiv.org/abs/1904.10167) | SegNet + DepthNet 两教师 → ~28M 学生（1 万张无标注 NYUv2 逐块融合特征） | NYUv2 上学生超过弱教师（mIoU 0.448→0.459，AbsRel 0.287→0.243）；要求编码器同构且无检测/姿态 |
| **JointDistill** | [arXiv:2505.10057](https://arxiv.org/abs/2505.10057) | depth + seg 双教师蒸馏共享学生，按验证集自适应调整教师权重并记 knowledge trajectory 防遗忘 | 仅两个稠密任务（无检测与姿态），作者明确指出多教师下学生梯度更易出错与遗忘 |
| **UniD** | [arXiv:2607.21592](https://arxiv.org/abs/2607.21592) | 8 个稠密专家在不相交数据上通过轻量 projector 在潜空间重建监督统一骨干，不存伪标签 | 证明 disjoint 数据 + 专家对齐可行，且对照证明**冻结强 VFM + DPT 头在 OOD 域明显更差**；但骨干为巨大 SD2 U-Net |
| **EdgeCrafter** | [arXiv:2603.18739](https://arxiv.org/abs/2603.18739) | 用检测专门化 DINOv3 特征蒸馏紧凑 ViT，再训练 ECDet/ECInsSeg/ECPose | **是三个分开训练的模型**（需 COCO 标注、无深度、未开源），不是单模型多任务先例 |
| **UNIC / DUNE / AM-RADIO / PHI-S / EUPE** | ECCV'24 / CVPR'25 / CVPR'24 / [2410.01680](https://arxiv.org/abs/2410.01680) / [2603.22387](https://arxiv.org/abs/2603.22387) | 将多个基础/2D+3D 模型特征蒸馏进单一编码器（per-teacher projector + 标准化 + teacher dropping / 各向同性旋转） | ① 多教师特征方差可差数个数量级（如 SAM φ²=27.26 对 CLIP 5.8e-4），**不标准化会被大方差教师吃掉**（PHI-S）；② 学生易偏科（DUNE 分割 −2.4 换深度，AM-RADIO 21M 小 CNN 仅 27.8）；③ EUPE 证明先汇成**代理教师 + 多分辨率阶段**优于直接对齐多教师（ADE 41.9→43.3→52.4）；④ **未见 2–15M YOLO 级多任务完整先例** |

---

## 3. 蒸馏机制、容量规律与 5 篇精读要点

1. **Hinton et al.（NIPS'14W, [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)）**：软目标提供类间相似性“暗知识”，降低低数据（3% 数据）下的方差；但温度 T 与软交叉熵**不适用于**无概率分布输出的回归/实例分支。
2. **FitNets（ICLR'15, [arXiv:1412.6550](https://arxiv.org/abs/1412.6550)）**：中间层特征蒸馏（hint + regressor）原设计为**第一阶段初始化**，第二阶段即撤掉 hint 损失，并非全程特征对齐。
3. **Cho & Hariharan（ICCV'19, [arXiv:1910.01348](https://arxiv.org/abs/1910.01348)）**：**教师准确率不能预测学生表现**，师生容量差过大时学生更差（WRN16-1 在教师宽度 >3 时退化，提高温度无效）。可直接拿走的配方：**不唯教师精度选教师、训练后期撤掉蒸馏损失**（证据基于 CNN 分类）。
4. **UNIC（ECCV'24, [arXiv:2408.05088](https://arxiv.org/abs/2408.05088)）**：多教师特征融合三件套（均用完即弃）：① 在线零均值单位方差标准化；② 每教师专属投影头 + 阶梯投影（ladder of projectors）；③ 按损失大小执行的 `teacher dropping` 防止被易学教师（DINO）带偏。**局限**：结论基于同容量 ViT-B 与线性探针，缩到 ViT-S 不再超过最强教师。
5. **Distillation Scaling Laws（ICML'25, [arXiv:2502.08606](https://arxiv.org/abs/2502.08606)）** & **Revisiting KD（[arXiv:2510.15516](https://arxiv.org/abs/2510.15516)）**：学生只通过教师的交叉熵受影响，算力受限时且教师现成时蒸馏合算（专为一学生训教师不划算）；数据量越小（κ≈0.05–0.3）KD 相对增益越大，且硬标签掉点显著大于软标签（主要在分类/LM 验证）。
6. **特征/检测/深度专项方法核验**：
   - **Depth Anything V2**（NeurIPS'24, [arXiv:2406.09414](https://arxiv.org/abs/2406.09414)）：明言师生规模差大时特征蒸馏未必有益，优先采用**标签级伪标签** + Scale-Shift-Invariant 损失 + 梯度匹配 + **忽略每图损失最高的 10% 区域**抑制坏伪标签；ViT-S 为 Apache-2.0（B/L 为 CC BY-NC）。
   - **KD4MTL**（ECCV'20W, [arXiv:2007.06889](https://arxiv.org/abs/2007.06889)）：用冻结专家特征 + **per-task 1×1 linear adaptor** 缓解同数据集稠密任务不平衡，**非**跨数据集异构教师通用框架。
   - **Wisdom of Committee**（[arXiv:2402.14035](https://arxiv.org/abs/2402.14035)）：异构教师**朴素平均**可把学生打到 **−12.5% GRR**（低于不蒸馏）。
   - **PKD**（NeurIPS'22, [arXiv:2207.02039](https://arxiv.org/abs/2207.02039)）：用皮尔逊相关系数替代直接 MSE 对齐特征（防大通道主导，等效先标准化）；**FGD**（CVPR'22, [arXiv:2111.11837](https://arxiv.org/abs/2111.11837)）：前景与全局关系检测特征 KD。
   - **MoKD**（[arXiv:2505.08170](https://arxiv.org/abs/2505.08170)）：刻画**任务损失 vs 蒸馏损失**的梯度冲突与主导（单任务实验，非教师间冲突）。

---

## 4. 多任务负迁移、任务分组、模型合并证伪与开源资产

1. **任务分组的机理与边界**：
   - **Standley et al.（ICML'20, [arXiv:1905.07553](https://arxiv.org/abs/1905.07553)）**：Taskonomy 5 个稠密任务（无检测）上，4M 联合网比满配 5 单任务网差 −19.0%，但比**同总预算**（各缩至 1/5）单任务网持平（+0.34%）；升至 16.5M 后成对任务亲和度相关性仅 **r = 0.08**——**任务亲疏关系随容量翻转，不可照搬分组**。
   - **Fifty et al.（NeurIPS'21, [arXiv:2109.04617](https://arxiv.org/abs/2109.04617)）**：TAG 一次联合训练估梯度交互分组，比全共享降 10.0% test loss（前提是分组模型总算力放宽）。
2. **梯度手术在标准正则下实证边际**：
   - Kurin et al.（NeurIPS'22）、Xin et al.（NeurIPS'22）及 GCond（2025）均表明加标准正则（L2/dropout/early stopping）后，PCGrad / CAGrad / GradNorm 等**未稳定优于固定加权求和**；
   - Leang et al.（ITSC'20）：检测损失与分割损失天然相差 **40–100 倍**，9 种动态加权只是 Pareto 换点而非帕累托改进（M2b-2 实测已复现此现象："伤害守恒"）。
3. **部分标注多任务**：
   - **SemiMTL**（WACV'22, [arXiv:2110.07197](https://arxiv.org/abs/2110.07197)）与 **StruMPL**（2026）：朴素掩码基线各任务收益高度不对称；
   - **Li, Liu & Bilen**（CVPR'22, [arXiv:2111.14893](https://arxiv.org/abs/2111.14893)）与 **JTR**（CVPR'24, [arXiv:2404.01976](https://arxiv.org/abs/2404.01976)）：未标任务预测与已标任务 GT 映射入条件化联合空间做跨任务一致性正则（Cityscapes 每图 1 标签时 mIoU 69.5→74.9）。
4. **模型合并已被证伪**：
   - **FusionBench**（[arXiv:2406.03280](https://arxiv.org/abs/2406.03280)）：NYUv2 上 Weight Averaging / Task Arithmetic / TIES 使分割从 52.0 跌至 33.6–39.0 mIoU，深度误差涨 30–40%；
   - **SIMO**（[arXiv:2504.11268](https://arxiv.org/abs/2504.11268)）：确认密集任务编码器与解码器表征错位导致直接合并失败。
5. **结构与开源生态核实**：
   - **S2M3**（[arXiv:2508.04271](https://arxiv.org/abs/2508.04271)）：拆分公共骨干 + 独立任务头按需调用；**YOLOP**（[arXiv:2108.11250](https://arxiv.org/abs/2108.11250)）：消融证明头范式（grid vs region）比骨干更影响多任务掉点；
   - **OmniDet**（`valeoai/WoodScape` `omnidet/`，Apache-2.0）：唯一现成 det+sem+depth 开源库但 2022-03 停更、鱼眼输入；**YOLOPv2 / HybridNets** 无深度无实例掩码；**MMRazor** 多教师（issue #597）未实现且 2024-06 停更；**TorchDistill** 在维护，多教师为 open issue #517。

---

## 5. 数据集核验矩阵（低视角 / 多真值备选）

| 数据集 | 视角与场景 | 规模与真值 | 许可与可用性 |
|---|---|---|---|
| **HARPER** | Spot 四足机械臂相机 640×480，动捕实验室 | 测试集 102 段 / 5,542 帧；同帧人体 3D 关节 + 对齐深度 | v0 历史实验服务器已备；低视角定量评测备选 |
| **Robot@Home2** | Giraff 0.92 m，真实 5 套公寓 | 8.7 万+ RGB-D 观测；逐像素语义 + 深度（无人体关键点） | CC BY 4.0，可直接下载（13 GB） |
| **HuRoN** | 扫地机底盘 ~0.35 m，大学楼室内 | 75 h 视频；仅自带伪标签（低分辨率，适作无标注域内池） | MIT，可下载 |
| **EgoPet** | 猫狗佩戴低视角，混合室内外 | 84 h 视频；仅交互时段标注 | CC BY-NC 4.0（132 GB，需申请） |
| **JRDB** | 社交移动机器人（近人眼），校园室内外 | 6 万帧；2D/3D 人框 + 60 万姿态 + 42.8 万全景掩码 + 稀疏 LiDAR/RGB-D | 需注册，研究用途（标注分三批对齐） |
| **ScanNet / ScanNet++** | 手持 iPad/iPhone，室内公寓 | 百万级帧；2D/3D 语义实例与传感器/渲染深度 | **非商用、签协议（所属组织/商业实体同受约束）** |
| **已排除** | `GOOSE`（户外越野）、`TPT-Bench`（全景 Theta，Other 许可） | — | 与低视角室内家庭任务不匹配 |
