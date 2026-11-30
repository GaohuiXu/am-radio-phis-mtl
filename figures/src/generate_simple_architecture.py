#!/usr/bin/env python3
"""
生成极简版「架构与核心机制一眼看懂示意图」（适合文档/移动端快速阅览）。
只保留核心模块与必要一句解释，大字号、高留白、零内部实验代号。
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

TEXT = "#0f172a"
SUB = "#334155"
MUTED = "#64748b"
SLATE_BG = "#f8fafc"
BORDER = "#cbd5e1"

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


def build_simple_svg() -> tuple[int, int, str]:
    W, H = 1280, 740
    p: List[str] = []

    p.append("""
    <defs>
      <filter id="sh" x="-4%" y="-4%" width="108%" height="112%">
        <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.06"/>
      </filter>
      <marker id="a-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#2563eb"/>
      </marker>
      <marker id="a-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#0d9488"/>
      </marker>
      <marker id="a-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#ea580c"/>
      </marker>
      <marker id="a-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#059669"/>
      </marker>
    </defs>
    """)

    # ================= TITLE =================
    p.append(f'<text x="36" y="44" font-size="25" font-weight="800" fill="{TEXT}">多教师表征聚合蒸馏 · 结构与核心机制简图</text>')
    p.append(f'<text x="36" y="70" font-size="14" fill="{MUTED}">把多个异构大专家“无标注浓缩”进 1 个端侧小模型，单次前向同时输出 4 项感知能力</text>')

    # ================= STAGE 1 (y = 90 .. 356) =================
    p.append(f'<rect x="36" y="90" width="1208" height="266" rx="16" fill="{SLATE_BG}" stroke="{BLUE_BD}" stroke-width="1.6"/>')
    p.append(f'<rect x="54" y="106" width="380" height="30" rx="7" fill="{BLUE}"/>')
    p.append(f'<text x="70" y="126" font-size="14.5" font-weight="700" fill="#ffffff">Stage 1 · 无标注多教师表征聚合（6 万无标注图）</text>')
    p.append(f'<text x="452" y="126" font-size="13" fill="{SUB}">零人工标注 · 70% 室内场景偏重</text>')

    # Col 1: Teachers (x = 54 .. 388)
    p.append(f'<rect x="54" y="150" width="334" height="190" rx="12" fill="#ffffff" stroke="{BLUE_BD}" stroke-width="1.5" filter="url(#sh)"/>')
    p.append(f'<text x="70" y="174" font-size="14.5" font-weight="700" fill="{BLUE_DARK}">异构大教师池（1,068M ~ 1,357M）</text>')

    t_pills = [
        (186, BLUE_BG, BLUE_BD, BLUE_DARK, "SigLIP-SO400M", "开放语义 / 零样本", False),
        (222, BLUE_BG, BLUE_BD, BLUE_DARK, "DINOv2-Large", "稠密结构 + 中层特征", False),
        (258, TEAL_BG, TEAL_BD, TEAL_DARK, "Depth-Anything-V2", "48×48 高频 3D 几何", False),
        (296, PURPLE_BG, PURPLE, PURPLE_DARK, "+ 热插拔新专家", "SAM2.1 边界 / DSINE 法线", True),
    ]
    for ty, bg, bd, fg, t1, t2, dashed in t_pills:
        d = 'stroke-dasharray="5 3"' if dashed else ""
        p.append(f'<rect x="68" y="{ty}" width="306" height="31" rx="7" fill="{bg}" stroke="{bd}" stroke-width="{1.5 if dashed else 1.1}" {d}/>')
        p.append(f'<text x="80" y="{ty + 20}" font-size="13" font-weight="700" fill="{fg}">{t1}</text>')
        p.append(f'<text x="362" y="{ty + 20}" text-anchor="end" font-size="12" fill="{SUB}">{t2}</text>')

    # Arrow 1 -> 2
    p.append(f'<path d="M 388 245 L 434 245" stroke="{BLUE}" stroke-width="3" fill="none" marker-end="url(#a-blue)"/>')

    # Col 2: Core Mechanism PHI-S (x = 438 .. 784)
    p.append(f'<rect x="438" y="150" width="346" height="190" rx="12" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="2" filter="url(#sh)"/>')
    p.append(f'<text x="611" y="178" text-anchor="middle" font-size="16" font-weight="800" fill="{BLUE_DARK}">核心机制：精确 PHI-S 方差归一化</text>')

    p.append(f'<rect x="456" y="192" width="310" height="44" rx="8" fill="{RED_BG}" stroke="{RED_BD}"/>')
    p.append(f'<text x="611" y="211" text-anchor="middle" font-size="12.5" font-weight="700" fill="{RED}">痛点：跨教师方差差 8,234× ~ 49,877×</text>')
    p.append(f'<text x="611" y="229" text-anchor="middle" font-size="11.5" fill="{SUB}">直接蒸馏 → 梯度失衡 981×、语义反跌</text>')

    p.append(f'<rect x="456" y="246" width="310" height="80" rx="8" fill="#ffffff" stroke="{TEAL_BD}" stroke-width="1.2"/>')
    p.append(f'<text x="611" y="268" text-anchor="middle" font-size="13" font-weight="700" fill="{TEAL_DARK}">正交各向同性归一化 + 双损失 + 多分辨率</text>')
    p.append(f'<text x="611" y="290" text-anchor="middle" font-size="13" font-weight="800" fill="{GREEN}">梯度倍比压至 1.4× ~ 2.1×（降近 500 倍）</text>')
    p.append(f'<text x="611" y="313" text-anchor="middle" font-size="11.5" fill="{MUTED}">→ 异构新专家零调权热插拔，无损逆变换</text>')

    # Bidirectional alignment arrow 2 <-> 3
    p.append(f'<path d="M 786 245 L 852 245" stroke="{GREEN}" stroke-width="3" fill="none" marker-end="url(#a-green)" marker-start="url(#a-green)"/>')
    p.append(f'<text x="819" y="232" text-anchor="middle" font-size="12" font-weight="700" fill="{GREEN_DARK}">表征对齐</text>')

    # Col 3: Unified Student Backbone + Disposable Adaptors (x = 856 .. 1226)
    p.append(f'<rect x="856" y="150" width="370" height="190" rx="12" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="2" filter="url(#sh)"/>')
    p.append(f'<rect x="856" y="150" width="370" height="36" rx="12" fill="{TEAL}"/>')
    p.append(f'<rect x="856" y="176" width="370" height="10" fill="{TEAL}"/>')
    p.append(f'<text x="1041" y="174" text-anchor="middle" font-size="15.5" font-weight="700" fill="#ffffff">统一轻量学生骨干：ViT-Small（21.7M）</text>')

    p.append(f'<rect x="874" y="198" width="334" height="58" rx="8" fill="#ffffff" stroke="{TEAL_BD}"/>')
    p.append(f'<text x="1041" y="220" text-anchor="middle" font-size="13" font-weight="700" fill="{TEXT}">每教师配独立 2 层 MLP 适配器吸收差异</text>')
    p.append(f'<text x="1041" y="242" text-anchor="middle" font-size="12" fill="{TEAL_DARK}">训练结束丢弃所有空间适配器 → 推理零开销</text>')

    p.append(f'<rect x="874" y="268" width="334" height="56" rx="8" fill="#ffffff" stroke="{PURPLE_BD}" stroke-width="1.4" stroke-dasharray="5 3"/>')
    p.append(f'<text x="1041" y="290" text-anchor="middle" font-size="13" font-weight="700" fill="{PURPLE_DARK}">与学生架构解耦 · 支持端侧替换</text>')
    p.append(f'<text x="1041" y="312" text-anchor="middle" font-size="12" fill="{SUB}">同套流程可无痛切换 ConvNeXt 等端侧卷积骨干</text>')

    # ================= BRIDGE (y = 356 .. 404) =================
    p.append(f'<path d="M 640 356 L 640 400" stroke="{TEAL}" stroke-width="3.6" fill="none" marker-end="url(#a-teal)"/>')
    p.append(f'<rect x="420" y="365" width="440" height="28" rx="14" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="1.5"/>')
    p.append(f'<text x="640" y="384" text-anchor="middle" font-size="13" font-weight="700" fill="{TEAL_DARK}">丢弃空间适配器 · 仅迁移统一学生骨干 + 零样本适配器</text>')

    # ================= STAGE 2 (y = 406 .. 680) =================
    p.append(f'<rect x="36" y="406" width="1208" height="274" rx="16" fill="{SLATE_BG}" stroke="{TEAL_BD}" stroke-width="1.6"/>')
    p.append(f'<rect x="54" y="422" width="398" height="30" rx="7" fill="{TEAL}"/>')
    p.append(f'<text x="70" y="442" font-size="14.5" font-weight="700" fill="#ffffff">Stage 2 · 多任务读出与分组解耦解码（795 张真值）</text>')
    p.append(f'<text x="468" y="442" font-size="13" fill="{SUB}">按任务物理特性“平滑组共享 + 法线独立”，单次前向同帧输出 4 能力</text>')

    # Col 1: Unified Backbone + 3 Adaptation Modes (x = 54 .. 334)
    p.append(f'<rect x="54" y="466" width="280" height="198" rx="12" fill="#ffffff" stroke="{TEAL}" stroke-width="1.8" filter="url(#sh)"/>')
    p.append(f'<text x="194" y="494" text-anchor="middle" font-size="15.5" font-weight="800" fill="{TEAL_DARK}">统一学生骨干</text>')
    p.append(f'<text x="194" y="516" text-anchor="middle" font-size="12.5" fill="{SUB}">一次前向抽出 4 层多尺度金字塔</text>')

    p.append(f'<line x1="74" y1="530" x2="314" y2="530" stroke="{BORDER}" stroke-width="1"/>')
    p.append(f'<text x="194" y="550" text-anchor="middle" font-size="12" font-weight="700" fill="{MUTED}">三种下游适配模式（按需选择）</text>')

    m_pills = [
        (560, TEAL_BG, TEAL_BD, TEAL_DARK, "冻结骨干", "0 冲突 · 已反超 +3.44%"),
        (594, PURPLE_BG, PURPLE_BD, PURPLE_DARK, "LoRA 解耦", "保零样本 0 漂移"),
        (628, BLUE_BG, BLUE_BD, BLUE_DARK, "平衡联合微调", "全员 >103% (+7.84%)"),
    ]
    for my, bg, bd, fg, m1, m2 in m_pills:
        p.append(f'<rect x="68" y="{my}" width="252" height="27" rx="6" fill="{bg}" stroke="{bd}" stroke-width="1.1"/>')
        p.append(f'<text x="80" y="{my + 18}" font-size="12" font-weight="700" fill="{fg}">{m1}</text>')
        p.append(f'<text x="308" y="{my + 18}" text-anchor="end" font-size="11.5" fill="{SUB}">{m2}</text>')

    # Arrows: Backbone -> 3 Decoder Branches
    p.append(f'<path d="M 334 508 L 386 508" stroke="{BLUE}" stroke-width="2.8" fill="none" marker-end="url(#a-blue)"/>')
    p.append(f'<path d="M 334 576 L 386 576" stroke="{ORANGE}" stroke-width="2.8" fill="none" marker-end="url(#a-orange)"/>')
    p.append(f'<path d="M 334 636 L 386 636" stroke="{GREEN}" stroke-width="2.8" fill="none" marker-end="url(#a-green)"/>')

    # Col 2: Grouped Decoupled Head / Neck Design (x = 390 .. 876)
    # Branch A: Seg + Depth Shared Neck
    p.append(f'<rect x="390" y="466" width="486" height="72" rx="10" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.6" filter="url(#sh)"/>')
    p.append(f'<text x="408" y="491" font-size="14.5" font-weight="800" fill="{BLUE_DARK}">平滑渐变组：语义 + 深度 共享 FPN Neck → 双轻头</text>')
    p.append(f'<text x="408" y="514" font-size="12.5" fill="{SUB}">两者均偏区域平滑与整体轮廓 · 共享省算力且实测零掉点</text>')
    p.append(f'<text x="408" y="531" font-size="11" fill="{BLUE}">（前期实测若把 3 个头硬合为 1 个共享 Neck 会独伤法线 +1.64°，故拆出法线）</text>')

    # Branch B: Independent Surface Normal Branch
    p.append(f'<rect x="390" y="548" width="486" height="58" rx="10" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="1.6" filter="url(#sh)"/>')
    p.append(f'<text x="408" y="572" font-size="14.5" font-weight="800" fill="{ORANGE_DARK}">突变方向组：3D 法线 物理独立 FPN + 独立预测头</text>')
    p.append(f'<text x="408" y="594" font-size="12.5" fill="{SUB}">隔离平滑干扰，完整保留墙角 / 桌沿 90° 朝向突变 + 深度几何一致性</text>')

    # Branch C: Zero-Shot Pass-Through
    p.append(f'<rect x="390" y="616" width="486" height="48" rx="10" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1.5" filter="url(#sh)"/>')
    p.append(f'<text x="408" y="638" font-size="14" font-weight="800" fill="{GREEN_DARK}">零样本直通：SigLIP 适配器 → PHI-S 逆变换 → 冻结文本匹配</text>')
    p.append(f'<text x="408" y="655" font-size="11.5" fill="{SUB}">100% 来自 Stage 1 预蒸馏，零下游分类标注，支持任意自由文本查询</text>')

    # Arrows: Branches -> 4 Outputs
    p.append(f'<path d="M 876 488 L 934 488" stroke="{BLUE}" stroke-width="2.5" fill="none" marker-end="url(#a-blue)"/>')
    p.append(f'<path d="M 876 520 L 934 536" stroke="{TEAL}" stroke-width="2.5" fill="none" marker-end="url(#a-teal)"/>')
    p.append(f'<path d="M 876 584 L 934 584" stroke="{ORANGE}" stroke-width="2.5" fill="none" marker-end="url(#a-orange)"/>')
    p.append(f'<path d="M 876 640 L 934 640" stroke="{GREEN}" stroke-width="2.5" fill="none" marker-end="url(#a-green)"/>')

    # Col 3: 4 Simultaneous Outputs (x = 938 .. 1226)
    outs = [
        (466, BLUE_BG, BLUE_BD, BLUE_DARK, "1. 语义分割", "62.85% mIoU"),
        (516, TEAL_BG, TEAL_BD, TEAL_DARK, "2. 米制深度", "0.1190 AbsRel"),
        (566, ORANGE_BG, ORANGE_BD, ORANGE_DARK, "3. 3D 表面法线", "19.41° 角误差"),
        (616, GREEN_BG, GREEN_BD, GREEN_DARK, "4. 开放词表零样本", "67.5% / 55.4%"),
    ]
    for oy, bg, bd, fg, oname, oval in outs:
        p.append(f'<rect x="938" y="{oy}" width="288" height="44" rx="9" fill="{bg}" stroke="{bd}" stroke-width="1.5" filter="url(#sh)"/>')
        p.append(f'<text x="954" y="{oy + 27}" font-size="14" font-weight="700" fill="{fg}">{oname}</text>')
        p.append(f'<text x="1210" y="{oy + 27}" text-anchor="end" font-size="14.5" font-weight="800" fill="{TEXT}">{oval}</text>')

    # ================= BOTTOM TAKEAWAY BAR =================
    p.append(f'<rect x="36" y="694" width="1208" height="34" rx="8" fill="{GREEN_BG}" stroke="{GREEN_BD}" stroke-width="1.2"/>')
    p.append(f'<text x="640" y="716" text-anchor="middle" font-size="13.5" font-weight="700" fill="{GREEN_DARK}">实测结论：单一 25.7M 小模型（省 62.8% 参数 / 55.8% 算力），冻结即反超 3 套独立单任务 +3.44%，平衡微调反超 +7.84%（三任务全员 &gt;103%）</text>')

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
            hits.append((pat, m.group(0)))
    if hits:
        print(f"ERROR: Codename detected: {hits}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    w, h, html = build_simple_svg()
    audit_no_codenames(html)
    html_path = SRC_DIR / "architecture_simple_overview.html"
    png_path = OUT_DIR / "architecture_simple_overview.png"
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
