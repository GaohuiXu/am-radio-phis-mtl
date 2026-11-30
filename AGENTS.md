# AGENTS.md

> 面向接手工程师与 AI 编程助手的项目开发规范、架构约束、代码模块索引与待办清单。

## 1. 当前架构基线

- **共享底座**：5 教师精确 PHI-S 预蒸馏的 `ConvNeXt-Tiny` 主干，经跨数据集联合微调后在 `384×512` 下单次前向同步输出 80 类检测、13 类语义分割、单目米制深度与 3D 表面法线（`31.76M / 85.96 GFLOPs`）。
- **扩展拓扑**：
  - **配置 A（精度优先 · 5+1）**：共享底座 + 冻结主干挂接 stride-4（`P2–P4`）人脸 5 关键点头 + 人框级联 `RTMPose-s / -t` 17 关键点姿态旁路；
  - **配置 B（低算力 · 4+2）**：共享底座 + `YuNet`（`640×640`）人脸旁路 + `RTMPose-t` 姿态旁路。
- **详细实测数据**见 [STATUS.md](STATUS.md) 与 [技术与验收报告](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E6%8A%80%E6%9C%AF%E4%B8%8E%E9%AA%8C%E6%94%B6%E6%8A%A5%E5%91%8A.md)；**权重路径与环境变量**见 [PATHS.md](PATHS.md)；**推理与训练执行命令**见 [代码与产线交接手册](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E4%BB%A3%E7%A0%81%E4%B8%8E%E4%BA%A7%E7%BA%BF%E4%BA%A4%E6%8E%A5%E6%89%8B%E5%86%8C.md)。

---

## 2. 推荐阅读顺序

1. [STATUS.md](STATUS.md) — 核心实测指标底账与各阶段实验汇总
2. [METRICS.md](METRICS.md) — 算力口径（`2×MACs`）、6 项任务评测协议与跨任务汇总指标（`Δm`）
3. [PATHS.md](PATHS.md) — 4 组参考权重路径、环境变量与特征缓存格式
4. [代码与产线交接手册](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E4%BB%A3%E7%A0%81%E4%B8%8E%E4%BA%A7%E7%BA%BF%E4%BA%A4%E6%8E%A5%E6%89%8B%E5%86%8C.md) — 最小推理示例、端到端训练命令、部署与排障
5. [DECISIONS.md](DECISIONS.md) & [RELATED.md](RELATED.md) — 关键设计取舍、已排除方案与相关工作核验

---

## 3. 评测与文档写作规范

1. **数字来源**：所有实测数字以 `STATUS.md` 和 `v1_runs/`、`v2_runs/` 下的原始 JSON 为准；文档表述保持平实客观，区分实测结论、官方事实与分析判断，避免内部实验编号与夸大修辞。
2. **评测口径隔离（详见 [METRICS.md](METRICS.md)）**：
   - 算力统一按 `GFLOPs = 2 × MACs` 统计，外部模型若原报 `1×MACs` 须先实测换算再对比；
   - 检测与姿态的 NMS / Top-Down 口径与 e2e（`nms=False`）口径分列标注；
   - NYUv2 绝对米制深度（`288×384` 与 `384×512`）与原生 `480×640` 中值对齐分表报告；
   - 跨任务汇总采用相对保留率与 Maninis `Δm` 并同时报告最差单项，禁止对异质指标求算术平均；
   - 严禁在 `COCO val2017`、`NYUv2 test`、`WIDER FACE val` 上调参或挑选 checkpoint，一律评测末轮权重 `last.pt`；`CelebA-5pt` 须标注域内与零样本差异。

---

## 4. 工程约束与注意事项

1. **四合一共享主干不可单任务解冻**：在不带全量四合一多任务回放的前提下解冻共享主干微调单一新任务，会导致 COCO 检测下降 `58%–67%`、NYUv2 稠密 `Δm` 退化 `26%–34%`。新增下游任务头若无多任务联合回放，须保持共享主干 `requires_grad=False`。
2. **`RTMPose` 导出必须锁定混合精度**：`RTMPose-t / -s` 的 GAU/RMSNorm 算子在全图 ONNX FP16 下会出现明显数值下溢（实测损失 `1.77–60.02 AP`）。导出 TensorRT / ONNX Runtime 时须保持 GAU/SimCC 头部为 FP32，并执行不少于 300 个 COCO GT 实例的 `|ΔAP| ≤ 0.5` 一致性回归测试。
3. **3D 表面法线须保持独立解码分支**：语义分割与深度估计可共享解码 Neck，但 3D 法线需要独立分支（将三者压缩至单一 128 维共享 Neck 会使法线均角误差恶化 `+1.6° ~ +3.9°`）。
4. **环境与资产边界**：运行脚本前按 [PATHS.md](PATHS.md) 设置 `PYTHONPATH` 与缓存目录环境变量；`.pt / .pth / .onnx / .tar / .pkl / .pdf` 重资产与原始数据集不纳入 Git 仓库。
5. **合规边界与安全发版**：
   - 架构代码可商用；研发参考权重含非商用上游教师及学术数据集，商用上线前需替换 Apache-2.0 深度教师（如 `Depth-Anything-V2-Small`）与自有合规数据重训；`SCRFD-500M-KPS` 仅限离线评测。
   - 后续开发使用独立 `git worktree` 隔离，合入前先通过离线零 GPU 单测：
     ```bash
     PYTHONPATH="$PWD/v1_code:$PWD" python3 v2_code/det_head.py
     PYTHONPATH="$PWD/v1_code:$PWD" python3 v2_code/convnext_lora.py
     ```

---

## 5. 代码与目录索引

| 路径 | 职责与核心入口 |
|---|---|
| `v1_code/phis.py` | 精确 PHI-S（Sylvester + Paley $H_{12}/H_{20}/H_{1152}$ 正交标准化与逆变换） |
| `v1_code/teachers_v2.py` | 5 位视觉教师封装与 GPU 向量化 INT8/FP16 打包 |
| `v1_code/extract_phase1_cache.py` | 离线 WebDataset 特征抽取器（支持 `--image-dir` / `--image-list` 本地数据集与自动拟合 `phis_stats_5t.pt`） |
| `v1_code/hybrid_student.py` & `v1_code/student_radio_v2.py` | `ConvNeXt-Tiny` 原生金字塔学生、`ViT-Small` 学生与 Stage 1/2 模型封装 |
| `v1_code/train_stage1_v2.py` & `v1_code/run_phase2_stage1.py` | Stage 1 预蒸馏训练与评测编排（支持 `--grad-accum`、`--resume`、`--no-eval-zs`、自动分片发现） |
| `v1_code/phase0_fast_mtl.py` & `v1_code/stage2_v13.py` | 特征级单次反向梯度归一化、分组解耦解码 Neck 与 `compile+FP16` 加速 |
| `v2_code/det_head.py` & `v2_code/convnext_lora.py` | 轻量 P3–P5 Anchor-Free 检测头、`Shared4In1Model` 与 `ConvNeXt-Tiny` 36 层 LoRA 静态合并（含离线单测） |
| `v2_code/coco_fast_io.py` | COCO 2017 并行下载与确定性切分（支持 `include_train=False` 仅拉验证集） |
| `v2_code/step1_dense_baselines.py` & `v2_code/step1_train_det.py` | 同架构稠密基线、原生高分缩放与四合一共享底座联合微调（量级匹配 1-bwd GradNorm） |
| `v2_code/step2_pose_eval_and_train.py` | 17 点人体姿态多路评测与 `RTMPoseONNXRunner`（内置 FP16/FP32 一致性守护，支持 `--work-dir`） |
| `v2_code/step2_face_eval_and_train.py` | 官方 WIDER FACE `.mat` + CelebA 5 点评测、四合一模型加载 `_load_d3_4in1` 与冻结 `LiteFPNFace5PtHead` |
| `v2_code/v0_audit_and_bench.py` | 算力（`2×MACs`）、端到端延迟、数据零泄漏与空间 CKA 审计脚本 |
| `v1_runs/` & `v2_runs/` | 全部已核验轻量 JSON 实测底账 |
| `experiments/` & `design/` | 分阶段实验记录（索引见 `experiments/README.md`）与历史方案/审阅文档 |
| `README.md` / `README_ZH.md` / `LICENSE` | 中英双语项目入口与 Apache-2.0 源码许可 |
| `reports/` & `figures/` | 2026-11-30 最终交付三件套（HTML 汇报、技术验收报告、交接手册）、中英双语架构图 `architecture_v2_overview[_zh].svg` 与实测推理对照图 |

---

## 6. 待办优化清单

1. **冻结 `P2–P4` 人脸 5 点头轻量化（目标 `15.39G → ≤ 4G`）**：
   - 将 `v2_code/step2_face_eval_and_train.py` 中 `LiteFPNFace5PtHead` 的标准 `3×3 128-ch` 卷积塔替换为深度可分离卷积（`DW-Sep 64/96-ch`）；
   - 保持四合一共享主干完全冻结，在官方 WIDER FACE `val` 上验证 `Easy/Med/Hard AP` 接近 `92.87 / 91.01 / 75.18` 且 `2×MACs ≤ 4G`。
2. **商用合规链路端到端重训**：
   - 在 `v1_code/teachers_v2.py` 将 `Depth-Anything-V2-Large`（CC BY-NC）替换为 `Depth-Anything-V2-Small`（Apache-2.0），按业务合规要求替换或移除 `DSINE`；
   - 使用自有合规无标注图像目录运行 `extract_phase1_cache.py --image-dir ...` → `run_phase2_stage1.py` → `step1_train_det.py` → 冻结主干重训自有合规人脸 5 点头。
3. **TensorRT / ONNX 端侧部署导出与回归验证**：
   - 导出四合一底座 + 轻量化冻结人脸头为单次前向 ONNX / TRT Engine（`384×512` FP16 相对误差 `< 0.1%`）；
   - `RTMPose` 导出保持 GAU/SimCC 头部 FP32 混合精度并通过 COCO GT-300 一致性回归。

---

## 7. 文档同步规则

| 变更内容 | 同步更新文件 |
|---|---|
| 新实验指标或新配置工作点 | `STATUS.md` + 对应 `experiments/*.md` + 轻量 JSON 归档至 `v2_runs/` |
| 架构决策或工程约束变更 | `DECISIONS.md`（追加记录，不删旧理由） |
| 评测协议或统计判据变更 | `METRICS.md` |
| 权重路径、环境变量或依赖变更 | `PATHS.md` + `requirements.txt` |
| 推理或训练命令变更 | `reports/2026-11-30_多教师表征聚合蒸馏_代码与产线交接手册.md` + 必要时更新 `README.md` 与本文件 |
