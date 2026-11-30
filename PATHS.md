# 资产清单、环境变量与缓存格式规范

> 本文件是模型权重布局、环境变量配置、Stage 1 离线特征缓存格式与依赖文件的唯一事实来源。
> `.pt / .onnx / .tar` 权重与缓存由 [.gitignore](.gitignore) 隔离，不纳入 Git 版本管理。

---

## 一、模型权重清单（置于 `$ASSET_ROOT/` 下）

通过 Release 或自有对象存储获取研发参考权重后，按以下相对目录放入数据盘目录 `$ASSET_ROOT`（例如 `/data/mtd_assets`）：

| 角色 | 相对路径（`$ASSET_ROOT/` 下） | 说明 | 合规状态 |
|---|---|---|---|
| **四合一共享底座**（必需） | `v2_step1/D3_joint_shared/last.pt` | `ConvNeXt-Tiny`（`31.76M / 85.96G @ 384×512`），同步输出 80 类检测、13 类分割、米制深度与 3D 法线 | 架构代码可商用；权重为研发验证版，量产需按合规链路重训 |
| **冻结 `P2–P4` 人脸 5 点头**（必需） | `v2_step2/face/F_shared_frozen_384/last.pt` | 直挂四合一主干（`+0.84M / +15.39G`），WIDER FACE `92.87 / 91.01 / 75.18` | 架构代码可商用；权重训于非商用学术集，量产需用自有合规数据重训 |
| **Stage 1 通用骨干（ConvNeXt-Tiny）**（推荐） | `phase2_ckpts/v1_4a_hybrid_5t/student_last.pt` | 5 教师预蒸馏 `ConvNeXt-Tiny`（`28.86M`），供四合一微调或新任务迁移 | 上游含非商用深度/法线教师，商用需替换为 Apache-2.0 教师重蒸 |
| **Stage 1 轻量骨干（ViT-Small）**（可选） | `phase2_ckpts/v1_2c_4t_dsine/student_last.pt` | 4 教师预蒸馏 `ViT-Small`（`21.67M`），对应轻量稠密路线（`24.4M / 31.8G`） | 同上 |

**外部旁路组件**：
- **17 关键点人体姿态（`RTMPose-t / -s`）**：OpenMMLab 官方 ONNX SDK（`v2_code/step2_pose_eval_and_train.py` 内置 `RTMPOSE_ASSETS` 自动下载至 `--work-dir`）；导出 TensorRT / ONNX Runtime 时须锁定 GAU/SimCC 头部为 FP32。
- **低算力人脸备选（`YuNet`）**：OpenCV Zoo（MIT 代码，`+0.053M / +0.688G @ 640×640`）。
- **离线评测参照（`SCRFD-500M-KPS`）**：非商用许可，仅作评测对照，不可进入生产部署。

---

## 二、环境变量与磁盘缓存重定向

所有脚本依赖 `v1_code` 模块路径；运行前需设置 `PYTHONPATH` 并将模型与编译缓存重定向至大容量数据盘，避免写入系统根盘 `/` 或 `$HOME`：

```bash
export PYTHONPATH="$PWD/v1_code:$PWD:${PYTHONPATH:-}"

export CACHE_ROOT="/data/cache/mtd"
mkdir -p "$CACHE_ROOT"/{hf,hf_datasets,torch,triton,inductor,timm,yolo,xdg,tmp}
export HF_HOME="$CACHE_ROOT/hf"
export HF_HUB_CACHE="$CACHE_ROOT/hf/hub"
export HF_DATASETS_CACHE="$CACHE_ROOT/hf_datasets"
export TORCH_HOME="$CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TIMM_CACHE_DIR="$CACHE_ROOT/timm"
export YOLO_CONFIG_DIR="$CACHE_ROOT/yolo"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TMPDIR="$CACHE_ROOT/tmp"
```

> `v1_code/extract_phase1_cache.py`、`v1_code/train_stage1_v2.py`、`v1_code/run_phase2_stage1.py` 与 `v2_code/v0_audit_and_bench.py` 的默认临时缓存目录均自动读取 `$TMPDIR`；如需进一步隔离滚动窗口缓存，可显式传入 `--win-cache-dir` / `--local-cache-dir`。

---

## 三、Stage 1 离线教师特征缓存契约

Stage 1 预蒸馏支持从任意本地无标注图像目录离线抽取 5 教师特征并自动拟合精确 `phis_stats_5t.pt`（完整执行命令见[代码与产线交接手册 §三](reports/2026-11-30_%E5%A4%9A%E6%95%99%E5%B8%88%E8%A1%A8%E5%BE%81%E8%81%9A%E5%90%88%E8%92%B8%E9%A6%8F_%E4%BB%A3%E7%A0%81%E4%B8%8E%E4%BA%A7%E7%BA%BF%E4%BA%A4%E6%8E%A5%E6%89%8B%E5%86%8C.md)）。输出目录布局如下：

```text
$CACHE_DIR/
├── shards/
│   ├── shard_000.tar / shard_000.tar.done   # WebDataset 分片（含逐 token INT8/FP16 量化特征与元信息）
│   └── ...
├── phis_stats_5t.pt                         # 自动拟合的精确 5 教师 PHI-S 均值与正交旋转统计量
├── manifest_v2.json
└── phase1b_summary.json
```

- **体积与耗时参考**：默认每张输入图像生成 2 个对齐裁剪视角（`wide` + 偏中下低视角 `low_view`），每个样本约占用 **`4.73 MB`**（`10,000` 张原图 × 2 视角 ≈ `95 GB`；传入 `--crops-per-image 1` 体积减半、速度翻倍）。单卡 NVIDIA L4 抽取速度约 `4.3 samples/s`，支持断点续抽。
- **下游自动适配**：Stage 1 训练器默认 `--end-shard 0` 自动扫描 `$CACHE_DIR/shards/` 下的全部有效分片，无需固定 60 片。

---

## 四、依赖文件说明

| 文件 | 用途 |
|---|---|
| [requirements.txt](requirements.txt) | 完整 GPU 运行时依赖（覆盖 `v1_code/` 与 `v2_code/`，含 `transformers>=4.56.0`、`sentencepiece`、`protobuf` 及无头容器 OpenCV 提示） |
| [requirements-colab-cli.txt](requirements-colab-cli.txt) | 可选：Google Colab 远端 CLI 控制端依赖（仅使用 `v1_code/run_colab_job.sh` 时需要） |
