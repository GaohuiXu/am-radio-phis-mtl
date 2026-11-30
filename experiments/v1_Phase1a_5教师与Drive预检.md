# v1.5 · Phase 1a 预检记录：5 位异构大教师、精确 PHI-S、INT8 量化与 5TB Google Drive 核验

> 设计契约：[2026-11-24_v1.5_工程优化与可归因迭代路线图.md](../design/2026-11-24_v1.5_%E5%B7%A5%E7%A8%8B%E4%BC%98%E5%8C%96%E4%B8%8E%E5%8F%AF%E5%BD%92%E5%9B%A0%E8%BF%AD%E4%BB%A3%E8%B7%AF%E7%BA%BF%E5%9B%BE.md)
> 原始实测报告：[phase1a_probe_report.json](../v1_runs/phase1a_probe/phase1a_probe_report.json) · [dsine_probe_report.json](../v1_runs/phase1a_probe/dsine_probe_report.json)
> 状态：**全部绿灯通过（2026-11-24）**。合计消耗 **`0.19 CU`**（`phase1a_probe` 0.17 CU + `probe_dsine2` 0.02 CU）。

---

## 1. 5 位异构大教师全量核验总表（合计 `1,357.40M` 参数，跨 ViT / Hiera / CNN 三大架构）【实测】

| 教师 | 模型 ID / 架构 | 参数 (M) | 输入分辨率 | 离线特征键与维度 | 存储格式 & 单样本大小 | 原始均值方差 $\varphi^2$ | PHI-S 最大余弦误差 | INT8 还原余弦 (原始 / PHI-S) |
|---|---|---:|---:|---|---|---:|---:|---:|
| **T1** | `google/siglip-so400m-patch14-384` (ViT) | `428.23` | `384×384` | `siglip_sum [1152]`<br>`siglip_pat [27×27×1152]` | FP16 (`2.2 KB`)<br>INT8 (`821.5 KB`) | `0.1720`<br>`2.3048` | `1.07e-6`<br>`1.07e-6` | `1.000000` / —<br>`0.999186` / **`0.998761`** |
| **T2** | `facebook/dinov2-large` (ViT) | `304.37` | `518×518` | `dino_cls [1024]`<br>`dino_pat [37×37×1024]`<br>`dino_mid [37×37×1024]` | FP16 (`2.0 KB`)<br>INT8 (`1371.7 KB`)<br>INT8 (`1371.7 KB`) | `1.8231`<br>`1.8722`<br>`0.0387` | `8.34e-7`<br>`8.94e-7`<br>`7.15e-7` | `1.000000` / —<br>`0.999876` / **`0.999876`**<br>`0.999917` / **`0.999915`** |
| **T3** | `depth-anything/Depth-Anything-V2-Large-hf` (ViT+DPT) | `335.32` | `518×518` | `dav2_pat [48×48×256]` | INT8 (`580.5 KB`) | **`1283.0978`** | `1.19e-6` | `0.999903` / **`0.999328`** |
| **T4** | `facebook/sam2.1-hiera-large` (Hiera+FPN) | `216.92` | `1024×1024` *(必选)* | `sam_pat [48×48×256]` | INT8 (`580.5 KB`) | `0.4925` | `1.07e-6` | `0.999905` / **`0.999857`** |
| **T5** | `hugoycj/DSINE-hub` (EffNet-B5 CNN + 射线解码器) | `72.56` | `512×512` | `dsine_pat [48×48×64]` (`decoder[2]`)<br>`dsine_nrm [48×48×3]` (3D 单位法线) | INT8 (`148.5 KB`)<br>FP16 (`13.8 KB`) | `0.1961`<br>— | `6.56e-7`<br>— | `0.999976` / **`0.999964`**<br>无损 FP16 |

- **关键发现**：
  1. **方差鸿沟扩大至 `33,155×`**（`dav2_pat` `1283.10` vs `dino_mid` `0.0387`），精确 PHI-S 将全部 8 组特征的几何余弦误差压至 **`6.56e-7 ~ 1.19e-6`**；
  2. **逐 Token 对称 INT8 量化几乎无损**：全部空间特征在 PHI-S 空间的还原余弦均高达 **`0.9988 ~ 0.99996`**，体积直降一半；
  3. **显存与吞吐**：5 教师常驻仅 `~2.7 GB`，`B=8` 峰值仅 `~7.5 GB`；实测 T4 上前 4 教师 `2.69 imgs/s`、`DSINE` `13.19 imgs/s`（合速 `~2.24 imgs/s`，预计 L4 BF16 可达 `~5.5–6.5 imgs/s`，60,000 样本约 `2.5–3.0h` / `~5–6 CU`）；
  4. **精确存储账**：每样本 `4.78 MB` 特征 + `~0.06 MB` 原图 JPEG = **`~4.84 MB`**，60,000 样本总计 **`~284 GB`**（仅占 5 TB Google Drive 的 **5.7%**）。

---

## 2. 基础设施与防踩坑核验【实测】

1. **Google Drive 5TB 挂载**：经 `setsid colab drivemount` 无 `SIGTTIN` 挂起成功挂载 `/content/drive/MyDrive/multi_teacher_distill/cache_v2`，FUSE 缓存写 `629.2 MB/s` / 读 `979.8 MB/s`。**工程红线**：VM 本地 FUSE 盘容量仅 `235 GB`，Phase 1b 写 ~284 GB 分片时须开启本地剩余盘监控（`< 40 GB` 时自动等待云端刷盘释放缓存）。
2. **`SAM2.1` 分辨率约束**：实测 `512×512` 会触发 Hiera 窗口 `view` 报错，必须输入原生 `1024×1024`（输出 `[B, 256, 64, 64]` 后池化到 `48×48×256`）。
3. **`DSINE` 依赖与批量调用**：需 `pip install -q geffnet`；自带 `infer_tensor` 硬编码 `batch=1`，须直接传 `[B, 3, 3]` 内参矩阵调用 `model(x, intrins=intrins)` 才能满速批量推理。
4. **3 大数据集零泄漏室内过滤字段**：`1aurent/ADE20K` 的 `scene` 含 `'indoor'`、`detection-datasets/coco` 含精确 80 类 ID、`tanganke/sun397` 匹配 129 个室内类（须排除含 `outdoor/exterior` 字样）。

---

## 3. Phase 1b 就绪状态与新会话一键接力手册

截至 2026-11-24 收工，Phase 1b 全部代码（`v1_code/teachers_v2.py`、`v1_code/extract_phase1_cache.py`、`v1_code/run_colab_job.sh`）已通过 `py_compile` / `bash -n` 及 32 样本端到端冒烟（`SMOKE READBACK OK`，17 字段 + 8 组 PHI-S 误差 `<1.19e-6`），并已完成针对 T4 `12.7 GB` 宿主机内存的 **`O(B)` 恒定低内存流式重构**（每批仅驻留 `4–8` 张原图、反域缓冲改 JPEG 压缩、shuffle 缓冲 `32`）。

**明日新会话接力两步走（避开晚间 503 高峰，优先拿 L4 `1.94 CU/hr` 或 A100）**：

1. *(可选，2 分钟 / `<0.05 CU`，免 Drive 授权)* 先验证 `O(B)` 恒定内存峰值（确认 `CPU peak < 5 GB`）：
   ```bash
   bash v1_code/run_colab_job.sh phase1b_ram_test "L4,T4" /content/outputs_ram_test v1_runs/phase1b_smoke \
     "python3 -u /content/extract_phase1_cache.py --num-shards 1 --start-shard 0 --end-shard 1 --samples-per-shard 128 --phis-shards 1 --no-drive-check --drive-dir /tmp/ram_test_v2 --local-out-dir /content/outputs_ram_test"
   ```
2. **正式 60 片全量断点续抽（1 次浏览器 Drive 授权 → 写满 60,000 样本至 `/MyDrive/multi_teacher_distill/cache_v2/` + 自动拟合 `phis_stats_5t.pt`）**：
   ```bash
   MOUNT_DRIVE=1 bash v1_code/run_colab_job.sh phase1b_extract "L4,A100,T4" /content/outputs_phase1b v1_runs/phase1b \
     "python3 -u /content/extract_phase1_cache.py --num-shards 60 --start-shard 0 --end-shard 60"
   ```
   - 预计耗时与成本：L4 上约 **`2.5–3.0h`（`~5–6 CU`）**，A100 上约 **`1.0–1.5h`（`~7–9 CU`）**；
   - 每片 1,000 样本写入 `.done` 标记，任何中断再次运行同一命令即可零浪费自动跳过已完成分片；
   - 跑完后立刻按 [2026-11-24_v1.5_工程优化与可归因迭代路线图.md](../design/2026-11-24_v1.5_%E5%B7%A5%E7%A8%8B%E4%BC%98%E5%8C%96%E4%B8%8E%E5%8F%AF%E5%BD%92%E5%9B%A0%E8%BF%AD%E4%BB%A3%E8%B7%AF%E7%BA%BF%E5%9B%BE.md) 进入 **Phase 2（`v1.1` → `v1.2` → `v1.3` → `v1.4` 单变量瀑布归因）**！
