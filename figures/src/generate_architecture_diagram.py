#!/usr/bin/env python3
"""
生成适合文档与分享展示的「多教师表征聚合蒸馏 · 两阶段总架构与 Head/Neck 设计示意图」
（HTML+SVG -> 2x Retina 白底高清 PNG）。
严格不使用任何内部实验代号。
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import List

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT

FONT = "Noto Sans CJK SC, Noto Sans, sans-serif"

# Palette
TEXT = "#0f172a"
SUB = "#334155"
MUTED = "#64748b"
BORDER = "#cbd5e1"
GRID = "#e2e8f0"

BLUE = "#2563eb"
BLUE_DARK = "#1e40af"
BLUE_BG = "#eff6ff"
BLUE_BD = "#93c5fd"

PURPLE = "#7c3aed"
PURPLE_DARK = "#5b21b6"
PURPLE_BG = "#f5f3ff"
PURPLE_BD = "#c4b5fd"

TEAL = "#0d9488"
TEAL_DARK = "#115e59"
TEAL_BG = "#f0fdfa"
TEAL_BD = "#5eead4"

GREEN = "#059669"
GREEN_DARK = "#065f46"
GREEN_BG = "#ecfdf5"
GREEN_BD = "#6ee7b7"

ORANGE = "#ea580c"
ORANGE_DARK = "#9a3412"
ORANGE_BG = "#fff7ed"
ORANGE_BD = "#fdba74"

RED = "#dc2626"
RED_BG = "#fef2f2"
RED_BD = "#fecaca"

SLATE_BG = "#f8fafc"


def build_architecture_svg() -> tuple[int, int, str]:
    W, H = 1480, 990
    p: List[str] = []

    # Defs: arrow markers + subtle drop shadow
    p.append("""
    <defs>
      <filter id="shadow" x="-4%" y="-4%" width="108%" height="110%">
        <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.06"/>
      </filter>
      <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#475569"/>
      </marker>
      <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#2563eb"/>
      </marker>
      <marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#7c3aed"/>
      </marker>
      <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#0d9488"/>
      </marker>
      <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#ea580c"/>
      </marker>
      <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#059669"/>
      </marker>
    </defs>
    """)

    # ================= HEADER =================
    p.append(f'<text x="36" y="42" font-size="24" font-weight="800" fill="{TEXT}">多教师表征聚合蒸馏 → 统一端侧多任务小模型：两阶段架构与解码设计</text>')
    p.append(f'<text x="36" y="68" font-size="13.5" fill="{MUTED}">核心思想：Stage 1 无标注聚合多领域异构大教师（支持热插拔扩展）→ Stage 2 低成本多任务读出（语义+深度共享融合，3D 法线物理独立，零样本直通）</text>')

    # Top-right summary pill
    p.append(f'<rect x="1152" y="20" width="292" height="52" rx="10" fill="{GREEN_BG}" stroke="{GREEN_BD}" stroke-width="1.3"/>')
    p.append(f'<text x="1298" y="41" text-anchor="middle" font-size="13" font-weight="700" fill="{GREEN_DARK}">1,068M~1,357M 教师 → 25.68M 统一学生</text>')
    p.append(f'<text x="1298" y="61" text-anchor="middle" font-size="11.5" fill="{TEAL_DARK}">压缩 41.6× · 省 62.8% 参数 / 55.8% 算力 · 单帧 4 能力</text>')

    # =========================================================================
    # STAGE 1 CONTAINER (y = 88 .. 492)
    # =========================================================================
    p.append(f'<rect x="36" y="88" width="1408" height="404" rx="14" fill="{SLATE_BG}" stroke="{BLUE_BD}" stroke-width="1.6"/>')
    # Stage 1 top banner pill
    p.append(f'<rect x="52" y="102" width="548" height="28" rx="6" fill="{BLUE}"/>')
    p.append(f'<text x="66" y="121" font-size="13.5" font-weight="700" fill="#ffffff">STAGE 1 · 无标注多教师表征聚合预蒸馏（60,000 张室内偏重样本 · 零人工标注）</text>')
    p.append(f'<text x="614" y="121" font-size="12" fill="{SUB}">输入：70% 室内 + 30% 通用（广角/低视角双裁剪，零 NYUv2 泄漏）· 离线特征库支持教师按需开关</text>')

    # --- Stage 1 Col 1: Teacher Pool (x = 52 .. 462) ---
    # Core 3 Teachers box
    p.append(f'<rect x="52" y="142" width="414" height="190" rx="10" fill="#ffffff" stroke="{BLUE_BD}" stroke-width="1.5" filter="url(#shadow)"/>')
    p.append(f'<text x="66" y="164" font-size="13.5" font-weight="700" fill="{BLUE_DARK}">当前核心 3 教师（已完成实测 · 合计 1,068M · 冻结离线抽取）</text>')

    core_teachers = [
        (175, BLUE_BG, BLUE_BD, BLUE_DARK, "SigLIP-SO400M（428M · ViT）", "全局图文摘要 [1152] + 空间语义 [27×27] → 零样本与开放语义"),
        (226, BLUE_BG, BLUE_BD, BLUE_DARK, "DINOv2-Large（304M · ViT）", "全局判别 + 空间结构 [37×37] + 第15层中层特征 → 稠密语义"),
        (277, TEAL_BG, TEAL_BD, TEAL_DARK, "Depth-Anything-V2-Large（335M · ViT+DPT）", "高频 3D 几何特征 [48×48×256]（4×密度）→ 深度与空间几何"),
    ]
    for ty, bg, bd, fg, tname, tdesc in core_teachers:
        p.append(f'<rect x="64" y="{ty}" width="390" height="44" rx="7" fill="{bg}" stroke="{bd}" stroke-width="1.1"/>')
        p.append(f'<text x="76" y="{ty + 18}" font-size="12.5" font-weight="700" fill="{fg}">{tname}</text>')
        p.append(f'<text x="76" y="{ty + 35}" font-size="11" fill="{SUB}">{tdesc}</text>')

    # Hot-Plug Expansion Slot box
    p.append(f'<rect x="52" y="344" width="414" height="134" rx="10" fill="{PURPLE_BG}" stroke="{PURPLE}" stroke-width="1.8" stroke-dasharray="6 4"/>')
    p.append(f'<rect x="64" y="352" width="166" height="20" rx="4" fill="{PURPLE}"/>')
    p.append(f'<text x="147" y="366" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">多教师热插拔扩展槽（零调权）</text>')
    p.append(f'<text x="238" y="366" font-size="11" font-weight="600" fill="{PURPLE_DARK}">云端正在验证 4/5 教师增量（共 1,357M）</text>')

    hot_teachers = [
        (378, "+ SAM2.1-Hiera-Large（217M · 分层 Hiera）", "48×48 精细物体边界特征 → 补强语义轮廓"),
        (417, "+ DSINE（73M · EffNet-B5 CNN）+ 未来任意专家", "48×48 法线特征 + 3D 单位法线直接余弦监督（可扩展姿态/检测）"),
    ]
    for hy, hname, hdesc in hot_teachers:
        p.append(f'<rect x="64" y="{hy}" width="390" height="33" rx="6" fill="#ffffff" stroke="{PURPLE_BD}" stroke-width="1.1"/>')
        p.append(f'<text x="74" y="{hy + 14}" font-size="11.5" font-weight="700" fill="{PURPLE_DARK}">{hname}</text>')
        p.append(f'<text x="74" y="{hy + 28}" font-size="10.5" fill="{SUB}">{hdesc}</text>')

    # Arrows: Teachers -> PHI-S Bridge
    p.append(f'<path d="M 466 238 L 516 238" stroke="{BLUE}" stroke-width="2.4" fill="none" marker-end="url(#arr-blue)"/>')
    p.append(f'<path d="M 466 410 L 492 410 L 492 316 L 516 316" stroke="{PURPLE}" stroke-width="2.2" stroke-dasharray="5 3" fill="none" marker-end="url(#arr-purple)"/>')

    # --- Stage 1 Col 2: PHI-S Normalization & Loss Bridge (x = 520 .. 836) ---
    p.append(f'<rect x="520" y="142" width="318" height="336" rx="10" fill="#ffffff" stroke="{BLUE}" stroke-width="1.8" filter="url(#shadow)"/>')
    p.append(f'<rect x="520" y="142" width="318" height="36" rx="10" fill="{BLUE_BG}"/>')
    p.append(f'<rect x="520" y="168" width="318" height="10" fill="{BLUE_BG}"/>')
    p.append(f'<text x="679" y="165" text-anchor="middle" font-size="14" font-weight="700" fill="{BLUE_DARK}">核心机制：精确 PHI-S 方差归一化</text>')

    # Why PHI-S problem callout
    p.append(f'<rect x="534" y="188" width="290" height="58" rx="7" fill="{RED_BG}" stroke="{RED_BD}" stroke-width="1"/>')
    p.append(f'<text x="545" y="206" font-size="11.5" font-weight="700" fill="{RED}">痛点：异构教师存在 8,234× ~ 49,877× 方差鸿沟</text>')
    p.append(f'<text x="545" y="223" font-size="11" fill="{SUB}">直接 MSE 导致深度教师独占 99.3% 梯度（最高 981×）</text>')
    p.append(f'<text x="545" y="239" font-size="11" fill="{SUB}">→ 下游语义倒退 -3.50，零样本崩溃至 2.8%</text>')

    # PHI-S math box
    p.append(f'<rect x="534" y="256" width="290" height="86" rx="7" fill="{TEAL_BG}" stroke="{TEAL_BD}" stroke-width="1.1"/>')
    p.append(f'<text x="545" y="274" font-size="12" font-weight="700" fill="{TEAL_DARK}">解法：PCA + Hadamard 精确正交变换</text>')
    p.append(f'<text x="545" y="293" font-size="11.5" font-weight="600" fill="{TEXT}">T̃ = (1 / φ) · H · Uᵀ (T − μ)   (通道方差严格 = 1.0)</text>')
    p.append(f'<text x="545" y="311" font-size="11" fill="{SUB}">• 精确构造 1152 / 1024 / 256 / 64 维正交矩阵</text>')
    p.append(f'<text x="545" y="328" font-size="11" fill="{SUB}">• 几何余弦保真误差 &lt;1.25×10⁻⁶，逆变换无损</text>')

    # Dual loss + effect box
    p.append(f'<rect x="534" y="352" width="290" height="114" rx="7" fill="{GREEN_BG}" stroke="{GREEN_BD}" stroke-width="1.1"/>')
    p.append(f'<text x="545" y="370" font-size="12" font-weight="700" fill="{GREEN_DARK}">对齐损失与多分辨率同步</text>')
    p.append(f'<text x="545" y="388" font-size="11" fill="{SUB}">• 0.7×余弦损失 + 0.3×Smooth-L1 双损失</text>')
    p.append(f'<text x="545" y="405" font-size="11" fill="{SUB}">• 256 / 320 / 384 随机多分辨率 + 教师组等权</text>')
    p.append(f'<text x="545" y="422" font-size="11" fill="{SUB}">• 法线专家额外提供 3D 单位向量直接余弦监督</text>')
    p.append(f'<text x="545" y="443" font-size="11.5" font-weight="700" fill="{GREEN_DARK}">实测效果：梯度倍比压至 1.39×~2.07×，热插拔免调权</text>')

    # Bidirectional supervision arrows between PHI-S and Adaptors
    p.append(f'<path d="M 838 286 L 888 286" stroke="{GREEN}" stroke-width="2.6" fill="none" marker-end="url(#arr-green)" marker-start="url(#arr-green)"/>')
    p.append(f'<text x="863" y="274" text-anchor="middle" font-size="11" font-weight="700" fill="{GREEN_DARK}">表征对齐</text>')

    # --- Stage 1 Col 3: Adaptors + Student Backbone (x = 892 .. 1428) ---
    # Adaptors column (x = 892 .. 1138)
    p.append(f'<rect x="892" y="142" width="248" height="336" rx="10" fill="#ffffff" stroke="{BORDER}" stroke-width="1.4" filter="url(#shadow)"/>')
    p.append(f'<text x="1016" y="164" text-anchor="middle" font-size="13.5" font-weight="700" fill="{TEXT}">独立 2 层非线性适配器</text>')
    p.append(f'<text x="1016" y="182" text-anchor="middle" font-size="11" fill="{MUTED}">LN → Linear → GELU → Linear</text>')

    adaptors = [
        (194, GREEN_BG, GREEN_BD, GREEN_DARK, "SigLIP 摘要适配器（保留）", "映射 [CLS] → 图文超球面（~1.6M）"),
        (246, SLATE_BG, BORDER, SUB, "SigLIP / DINOv2 空间适配器", "双线性网格对齐（训练后丢弃）"),
        (298, TEAL_BG, TEAL_BD, TEAL_DARK, "DINOv2 中间层适配器（新增）", "直接对齐学生第 7 层（训练后丢弃）"),
        (350, TEAL_BG, TEAL_BD, TEAL_DARK, "Depth-Anything-V2 适配器", "48×48 高频几何对齐（训练后丢弃）"),
        (402, PURPLE_BG, PURPLE_BD, PURPLE_DARK, "热插拔适配器（SAM2.1 / DSINE）", "按启用教师自动挂载（训练后丢弃）"),
    ]
    for ay, bg, bd, fg, aname, adesc in adaptors:
        dash = 'stroke-dasharray="4 3"' if ay == 402 else ""
        p.append(f'<rect x="904" y="{ay}" width="224" height="44" rx="6" fill="{bg}" stroke="{bd}" stroke-width="1.1" {dash}/>')
        p.append(f'<text x="914" y="{ay + 18}" font-size="11.5" font-weight="700" fill="{fg}">{aname}</text>')
        p.append(f'<text x="914" y="{ay + 35}" font-size="10.2" fill="{MUTED}">{adesc}</text>')

    p.append(f'<text x="1016" y="466" text-anchor="middle" font-size="10.8" font-weight="600" fill="{TEAL_DARK}">空间适配器仅训练期存在 · 推理零开销</text>')

    # Arrows: Student -> Adaptors (leftward from student to adaptors)
    p.append(f'<path d="M 1184 216 L 1142 216" stroke="{GREEN}" stroke-width="2.2" fill="none" marker-end="url(#arr-green)"/>')
    p.append(f'<path d="M 1184 320 L 1142 320" stroke="{TEAL}" stroke-width="2.2" fill="none" marker-end="url(#arr-teal)"/>')
    p.append(f'<path d="M 1184 384 L 1142 384" stroke="{BLUE}" stroke-width="2.2" fill="none" marker-end="url(#arr-blue)"/>')

    # Student Backbone Card in Stage 1 (x = 1184 .. 1428)
    p.append(f'<rect x="1184" y="142" width="244" height="336" rx="10" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="2" filter="url(#shadow)"/>')
    p.append(f'<rect x="1184" y="142" width="244" height="38" rx="10" fill="{TEAL}"/>')
    p.append(f'<rect x="1184" y="170" width="244" height="10" fill="{TEAL}"/>')
    p.append(f'<text x="1306" y="166" text-anchor="middle" font-size="14" font-weight="700" fill="#ffffff">统一轻量学生骨干</text>')

    p.append(f'<rect x="1198" y="192" width="216" height="96" rx="8" fill="#ffffff" stroke="{TEAL_BD}" stroke-width="1.2"/>')
    p.append(f'<text x="1306" y="213" text-anchor="middle" font-size="13.5" font-weight="700" fill="{TEAL_DARK}">ViT-Small（21.67M）</text>')
    p.append(f'<text x="1306" y="232" text-anchor="middle" font-size="11" fill="{SUB}">12 层 Transformer · 384 维</text>')
    p.append(f'<text x="1306" y="251" text-anchor="middle" font-size="11" fill="{SUB}">输出：[CLS] 摘要 + 末层网格</text>')
    p.append(f'<text x="1306" y="270" text-anchor="middle" font-size="11" font-weight="600" fill="{TEAL}">+ 第 7 层中间特征直连监督</text>')

    p.append(f'<rect x="1198" y="302" width="216" height="84" rx="8" fill="#ffffff" stroke="{PURPLE_BD}" stroke-width="1.4" stroke-dasharray="5 3"/>')
    p.append(f'<text x="1306" y="322" text-anchor="middle" font-size="12" font-weight="700" fill="{PURPLE_DARK}">学生架构解耦（可无缝替换）</text>')
    p.append(f'<text x="1306" y="341" text-anchor="middle" font-size="11" fill="{SUB}">同一离线库与 PHI-S 可直接蒸馏至</text>')
    p.append(f'<text x="1306" y="358" text-anchor="middle" font-size="11.5" font-weight="700" fill="{PURPLE}">ConvNeXt-Tiny 等端侧卷积骨干</text>')
    p.append(f'<text x="1306" y="375" text-anchor="middle" font-size="10.5" fill="{MUTED}">自带 stride 4/8/16/32 原生金字塔</text>')

    p.append(f'<rect x="1198" y="398" width="216" height="66" rx="8" fill="{GREEN_BG}" stroke="{GREEN_BD}" stroke-width="1.1"/>')
    p.append(f'<text x="1306" y="418" text-anchor="middle" font-size="11.5" font-weight="700" fill="{GREEN_DARK}">Stage 1 预蒸馏结束实测</text>')
    p.append(f'<text x="1306" y="436" text-anchor="middle" font-size="11" fill="{SUB}">深度重建 R² = 0.93 · 图文余弦 0.83</text>')
    p.append(f'<text x="1306" y="453" text-anchor="middle" font-size="11" font-weight="700" fill="{GREEN_DARK}">零样本 CIFAR10 67.5% / Pets 55.4%</text>')

    # =========================================================================
    # TRANSITION BRIDGE (Stage 1 -> Stage 2, y = 492 .. 536)
    # =========================================================================
    p.append(f'<path d="M 740 492 L 740 532" stroke="{TEAL}" stroke-width="3.2" fill="none" marker-end="url(#arr-teal)"/>')
    p.append(f'<rect x="444" y="500" width="592" height="26" rx="13" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="1.3"/>')
    p.append(f'<text x="740" y="517" text-anchor="middle" font-size="12" font-weight="700" fill="{TEAL_DARK}">权重交接：丢弃所有空间适配器（零推理开销），仅迁移统一学生骨干（21.67M）+ 图文零样本适配器</text>')

    # =========================================================================
    # STAGE 2 CONTAINER (y = 538 .. 966)
    # =========================================================================
    p.append(f'<rect x="36" y="538" width="1408" height="428" rx="14" fill="{SLATE_BG}" stroke="{TEAL_BD}" stroke-width="1.6"/>')
    p.append(f'<rect x="52" y="552" width="490" height="28" rx="6" fill="{TEAL}"/>')
    p.append(f'<text x="66" y="571" font-size="13.5" font-weight="700" fill="#ffffff">STAGE 2 · 多任务读出、骨干适配谱系与 Head / Neck 分组解耦架构设计</text>')
    p.append(f'<text x="558" y="571" font-size="12" fill="{SUB}">下游仅用 795 张 NYUv2 室内多任务真值（288×384 主口径 + 384×512 高分视觉口径）；零样本分类零下游训练</text>')

    # --- Stage 2 Col 1: Backbone + 3 Adaptation Modes (x = 52 .. 366) ---
    p.append(f'<rect x="52" y="592" width="318" height="358" rx="10" fill="#ffffff" stroke="{TEAL}" stroke-width="1.6" filter="url(#shadow)"/>')
    p.append(f'<text x="211" y="615" text-anchor="middle" font-size="14" font-weight="700" fill="{TEAL_DARK}">统一多教师学生骨干（21.67M）</text>')
    p.append(f'<text x="211" y="633" text-anchor="middle" font-size="11" fill="{MUTED}">抽取 4 层多尺度金字塔（blocks 2 / 5 / 8 / 11）+ [CLS]</text>')

    # Mini pyramid diagram inside col 1
    p.append(f'<rect x="66" y="644" width="290" height="46" rx="7" fill="{TEAL_BG}" stroke="{TEAL_BD}"/>')
    p.append(f'<text x="211" y="663" text-anchor="middle" font-size="11.5" font-weight="700" fill="{TEAL_DARK}">浅层 Block 2 → 中层 Block 5 / 8 → 深层 Block 11</text>')
    p.append(f'<text x="211" y="681" text-anchor="middle" font-size="10.5" fill="{SUB}">同一次前向同时供 3 个稠密任务 + 零样本分支复用</text>')

    p.append(f'<text x="66" y="710" font-size="12" font-weight="700" fill="{TEXT}">按业务需求切换 3 种骨干适配模式：</text>')

    modes = [
        (720, TEAL_BG, TEAL_BD, TEAL_DARK, "① 100% 冻结骨干（0 冲突 · 0 漂移）", "仅训轻量解码头，6万样本即反超 3 套单任务", "综合净增 +3.44% · 零样本 67.5% / 55.4% 零漂移"),
        (794, PURPLE_BG, PURPLE_BD, PURPLE_DARK, "② 低秩残差解耦（LoRA · 0 零样本漂移）", "主干不动确保开放词表零样本物理 0.0% 漂移", "稠密任务走 LoRA 残差，部署时静态融回零延迟"),
        (868, BLUE_BG, BLUE_BD, BLUE_DARK, "③ 平衡联合微调（最高精度 · 全员 >103%）", "5 轮热身 + 特征级逐任务梯度归一化联合微调", "三任务全员超标尺（正加第 4 零样本等范数池）"),
    ]
    for my, bg, bd, fg, mname, mline1, mline2 in modes:
        p.append(f'<rect x="66" y="{my}" width="290" height="64" rx="7" fill="{bg}" stroke="{bd}" stroke-width="1.1"/>')
        p.append(f'<text x="76" y="{my + 22}" font-size="12" font-weight="700" fill="{fg}">{mname}</text>')
        p.append(f'<text x="76" y="{my + 41}" font-size="10.5" fill="{SUB}">{mline1}</text>')
        p.append(f'<text x="76" y="{my + 56}" font-size="10.5" fill="{SUB}">{mline2}</text>')

    # Arrows: Backbone -> Head/Neck Design (3 streams)
    p.append(f'<path d="M 370 676 L 418 676" stroke="{BLUE}" stroke-width="2.4" fill="none" marker-end="url(#arr-blue)"/>')
    p.append(f'<path d="M 370 806 L 418 806" stroke="{ORANGE}" stroke-width="2.4" fill="none" marker-end="url(#arr-orange)"/>')
    p.append(f'<path d="M 370 912 L 418 912" stroke="{GREEN}" stroke-width="2.4" fill="none" marker-end="url(#arr-green)"/>')

    # --- Stage 2 Col 2: Head / Neck Architecture Design (x = 422 .. 1084) ---
    p.append(f'<rect x="422" y="592" width="662" height="358" rx="10" fill="#ffffff" stroke="{BLUE}" stroke-width="1.8" filter="url(#shadow)"/>')
    p.append(f'<rect x="422" y="592" width="662" height="34" rx="10" fill="{BLUE_BG}"/>')
    p.append(f'<rect x="422" y="616" width="662" height="10" fill="{BLUE_BG}"/>')
    p.append(f'<text x="438" y="614" font-size="13.5" font-weight="700" fill="{BLUE_DARK}">Head / Neck 解码架构设计：「分组共享 + 物理独立」</text>')

    # Architecture comparison strip at top-right of header
    p.append(f'<rect x="832" y="598" width="238" height="22" rx="11" fill="{RED_BG}" stroke="{RED_BD}"/>')
    p.append(f'<text x="951" y="613" text-anchor="middle" font-size="10.8" font-weight="700" fill="{RED}">已证伪 ❌：三合一全共享伤法线 +1.64°</text>')

    # Branch A: Seg + Depth Shared Smooth FPN Neck (y = 635 .. 735)
    p.append(f'<rect x="436" y="635" width="634" height="100" rx="9" fill="{BLUE_BG}" stroke="{BLUE_BD}" stroke-width="1.4"/>')
    p.append(f'<text x="450" y="654" font-size="12.5" font-weight="700" fill="{BLUE_DARK}">分支 A · 平滑渐变组：语义 + 深度共享 128 维 FPN Neck</text>')
    p.append(f'<text x="1058" y="654" text-anchor="end" font-size="11" font-weight="600" fill="{BLUE}">较 3 独立头省 ~9.4% 算力 · 实测零掉点</text>')

    # Inside Branch A: Shared Neck -> 2 Lite Heads
    p.append(f'<rect x="450" y="663" width="260" height="63" rx="7" fill="#ffffff" stroke="{BLUE}" stroke-width="1.3"/>')
    p.append(f'<text x="580" y="683" text-anchor="middle" font-size="12" font-weight="700" fill="{BLUE_DARK}">共享 128 维 1/4 分辨率 FPN Neck</text>')
    p.append(f'<text x="580" y="700" text-anchor="middle" font-size="10.5" fill="{SUB}">融合 4 层金字塔（blocks 2/5/8/11）</text>')
    p.append(f'<text x="580" y="716" text-anchor="middle" font-size="10.5" fill="{MUTED}">两者均偏好空间平滑与物体整体轮廓</text>')

    p.append(f'<path d="M 710 680 L 748 680" stroke="{BLUE}" stroke-width="2" fill="none" marker-end="url(#arr-blue)"/>')
    p.append(f'<path d="M 710 711 L 748 711" stroke="{BLUE}" stroke-width="2" fill="none" marker-end="url(#arr-blue)"/>')

    p.append(f'<rect x="752" y="663" width="306" height="29" rx="6" fill="#ffffff" stroke="{BLUE_BD}"/>')
    p.append(f'<text x="764" y="682" font-size="11.5" font-weight="700" fill="{TEXT}">轻预测头 1：语义分割头</text>')
    p.append(f'<text x="900" y="682" font-size="10.5" fill="{BLUE_DARK}">128→64→13类 · CE+Soft Dice</text>')

    p.append(f'<rect x="752" y="697" width="306" height="29" rx="6" fill="#ffffff" stroke="{BLUE_BD}"/>')
    p.append(f'<text x="764" y="716" font-size="11.5" font-weight="700" fill="{TEXT}">轻预测头 2：米制深度头</text>')
    p.append(f'<text x="900" y="716" font-size="10.5" fill="{BLUE_DARK}">128→64→1通道 · SI+梯度损失</text>')

    # Branch B: Independent Surface Normal FPN + Head (y = 757 .. 857) -> clean 22px gap for consistency badge!
    p.append(f'<rect x="436" y="757" width="634" height="100" rx="9" fill="{ORANGE_BG}" stroke="{ORANGE_BD}" stroke-width="1.5"/>')
    p.append(f'<text x="450" y="776" font-size="12.5" font-weight="700" fill="{ORANGE_DARK}">分支 B · 突变方向组：3D 法线物理独立 FPN + 头</text>')
    p.append(f'<text x="1058" y="776" text-anchor="end" font-size="11" font-weight="600" fill="{ORANGE}">隔离平滑干扰 · 保住墙角 90° 锐边</text>')

    p.append(f'<rect x="450" y="786" width="260" height="60" rx="7" fill="#ffffff" stroke="{ORANGE}" stroke-width="1.3"/>')
    p.append(f'<text x="580" y="807" text-anchor="middle" font-size="12" font-weight="700" fill="{ORANGE_DARK}">独立法线 128 维 FPN 分支</text>')
    p.append(f'<text x="580" y="824" text-anchor="middle" font-size="10.5" fill="{SUB}">不与语义/深度争抢 1/4 分辨率融合通道</text>')
    p.append(f'<text x="580" y="839" text-anchor="middle" font-size="10.5" fill="{MUTED}">专职保留平面法向阶跃与局部高频几何</text>')

    p.append(f'<path d="M 710 816 L 748 816" stroke="{ORANGE}" stroke-width="2" fill="none" marker-end="url(#arr-orange)"/>')

    p.append(f'<rect x="752" y="786" width="306" height="60" rx="6" fill="#ffffff" stroke="{ORANGE_BD}"/>')
    p.append(f'<text x="764" y="807" font-size="11.5" font-weight="700" fill="{TEXT}">独立法线预测头（128→64→3 单位向量）</text>')
    p.append(f'<text x="764" y="824" font-size="10.5" fill="{ORANGE_DARK}">损失：角余弦损失 + 与深度的像素级几何一致性约束</text>')
    p.append(f'<text x="764" y="839" font-size="10.2" fill="{MUTED}">（已完成主表采用 3× 独立同构头，本方案为升级减脂版）</text>')

    # Vertical dashed consistency connector routed through the open whitespace corridor at x=812!
    p.append(f'<path d="M 812 726 L 812 785" stroke="{PURPLE}" stroke-width="1.6" stroke-dasharray="3 2" fill="none" marker-end="url(#arr-purple)" marker-start="url(#arr-purple)"/>')
    p.append(f'<rect x="740" y="737" width="144" height="18" rx="9" fill="{PURPLE_BG}" stroke="{PURPLE_BD}"/>')
    p.append(f'<text x="812" y="750" text-anchor="middle" font-size="10" font-weight="700" fill="{PURPLE_DARK}">深度梯度 ⊥ 法线一致性</text>')

    # Branch C: Zero-Shot Open-Vocab Pass-Through (y = 867 .. 941)
    p.append(f'<rect x="436" y="867" width="634" height="74" rx="9" fill="{GREEN_BG}" stroke="{GREEN_BD}" stroke-width="1.4"/>')
    p.append(f'<text x="450" y="887" font-size="12.5" font-weight="700" fill="{GREEN_DARK}">分支 C · 开放词表零样本直通路径（100% 来自 Stage 1 · 零下游分类标注）</text>')

    p.append(f'<rect x="450" y="896" width="182" height="35" rx="6" fill="#ffffff" stroke="{GREEN_BD}"/>')
    p.append(f'<text x="541" y="918" text-anchor="middle" font-size="11.2" font-weight="600" fill="{TEXT}">保留的 SigLIP 摘要适配器</text>')
    p.append(f'<path d="M 632 913 L 664 913" stroke="{GREEN}" stroke-width="2" fill="none" marker-end="url(#arr-green)"/>')

    p.append(f'<rect x="668" y="896" width="176" height="35" rx="6" fill="#ffffff" stroke="{GREEN_BD}"/>')
    p.append(f'<text x="756" y="918" text-anchor="middle" font-size="11.2" font-weight="600" fill="{TEXT}">PHI-S 精确无损逆变换</text>')
    p.append(f'<path d="M 844 913 L 876 913" stroke="{GREEN}" stroke-width="2" fill="none" marker-end="url(#arr-green)"/>')

    p.append(f'<rect x="880" y="896" width="178" height="35" rx="6" fill="#ffffff" stroke="{GREEN_BD}"/>')
    p.append(f'<text x="969" y="918" text-anchor="middle" font-size="11.2" font-weight="600" fill="{GREEN_DARK}">冻结文本编码器点积匹配</text>')

    # Arrows: Head/Neck -> Outputs
    p.append(f'<path d="M 1084 680 L 1134 680" stroke="{BLUE}" stroke-width="2.2" fill="none" marker-end="url(#arr-blue)"/>')
    p.append(f'<path d="M 1084 720 L 1134 756" stroke="{TEAL}" stroke-width="2.2" fill="none" marker-end="url(#arr-teal)"/>')
    p.append(f'<path d="M 1084 812 L 1134 832" stroke="{ORANGE}" stroke-width="2.2" fill="none" marker-end="url(#arr-orange)"/>')
    p.append(f'<path d="M 1084 908 L 1134 908" stroke="{GREEN}" stroke-width="2.2" fill="none" marker-end="url(#arr-green)"/>')

    # --- Stage 2 Col 3: 4 Simultaneous Outputs & Current Best Metrics (x = 1138 .. 1428) ---
    p.append(f'<rect x="1138" y="592" width="290" height="358" rx="10" fill="#ffffff" stroke="{GREEN}" stroke-width="1.8" filter="url(#shadow)"/>')
    p.append(f'<rect x="1138" y="592" width="290" height="36" rx="10" fill="{GREEN}"/>')
    p.append(f'<rect x="1138" y="618" width="290" height="10" fill="{GREEN}"/>')
    p.append(f'<text x="1283" y="615" text-anchor="middle" font-size="13.5" font-weight="700" fill="#ffffff">单次前向同帧 4 项输出（当前实测）</text>')

    outputs = [
        (642, BLUE_BG, BLUE_BD, BLUE_DARK, "1. 13 类语义分割", "mIoU 62.85%（冻结 60.80%）", "相对 3 套单任务保留率 104.1%"),
        (718, TEAL_BG, TEAL_BD, TEAL_DARK, "2. 单目米制深度", "AbsRel 0.1190 · δ1 87.6%", "相对 3 套单任务保留率 119.7%"),
        (794, ORANGE_BG, ORANGE_BD, ORANGE_DARK, "3. 3D 表面法线", "角误差 19.41°（<11.25° 44.6%）", "相对 3 套单任务保留率 103.1%"),
        (870, GREEN_BG, GREEN_BD, GREEN_DARK, "4. 开放词表零样本识别", "CIFAR-10 67.5% · Pets-37 55.4%", "自由文本查询 · 无需下游分类标注"),
    ]
    for oy, bg, bd, fg, oname, omain, osub in outputs:
        p.append(f'<rect x="1152" y="{oy}" width="262" height="66" rx="7" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        p.append(f'<text x="1164" y="{oy + 20}" font-size="12.5" font-weight="700" fill="{fg}">{oname}</text>')
        p.append(f'<text x="1164" y="{oy + 40}" font-size="12" font-weight="700" fill="{TEXT}">{omain}</text>')
        p.append(f'<text x="1164" y="{oy + 57}" font-size="10.5" fill="{SUB}">{osub}</text>')

    # Bottom footer
    p.append(f'<text x="36" y="982" font-size="11.5" fill="{MUTED}">当前三任务综合相对 3 套独立单任务全参微调（69.00M / 79.24G）已实现 +7.84% 正迁移反超（最差任务保留率 103.05%）；骨干 100% 冻结态即反超 +3.44%。</text>')

    html = (
        f'<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        f'<style>html,body{{margin:0;padding:0;background:#ffffff;overflow:hidden;}}</style></head>\n'
        f'<body data-size="{W}x{H}">\n'
        f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="{FONT}">\n'
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n'
        + "\n".join(p)
        + "\n</svg>\n</body></html>\n"
    )
    return W, H, html


def audit_no_codenames(html: str) -> None:
    patterns = [
        r'\bE[0-4]\b', r'E[0-4]_', r'\bP0\b', r'P0_', r'\bA0[ab]\b', r'\bB0\b', r'\bC0\b',
        r'\bv0\b', r'\bv1\b', r'\bv1\.[0-9][a-z]?\b', r'v1_[0-9]',
        r'\bM[0-5][ab]?\b', r'Phase\s*[0-2]', r'Session\s*[1-5]', r'Wave\s*[1-2]',
        r'\bs1\b', r'\bs2[ab]?\b', r'\bs3\b', r'\bs5\b', r'3×ST', r'3xST', r'3T@', r'HR48',
        r'\bDay\s*[1-7]\b',
    ]
    hits = []
    for pat in patterns:
        for m in re.finditer(pat, html, re.IGNORECASE):
            hits.append((pat, m.group(0), html[max(0, m.start()-15):min(len(html), m.end()+15)]))
    if hits:
        print(f"ERROR: Codename detected: {hits}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    w, h, html = build_architecture_svg()
    audit_no_codenames(html)
    html_path = SRC_DIR / "architecture_stage1_stage2_overview.html"
    png_path = OUT_DIR / "architecture_stage1_stage2_overview.png"
    html_path.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={w},{h}",
            f"--screenshot={png_path}",
            f"file://{html_path}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Rendered {png_path} ({w}x{h} @2x = {w*2}x{h*2}px) [0 codenames]")


if __name__ == "__main__":
    main()
