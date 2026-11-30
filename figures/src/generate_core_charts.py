#!/usr/bin/env python3
"""
生成「架构 · 机制 · 数据」核心实验静态图表（HTML+SVG -> 2x Retina 白底 PNG）。
严格不使用任何内部实验代号，全部采用直白中文命名。
"""

from __future__ import annotations

import math
import pathlib
import re
import subprocess
import sys
from typing import List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT

FONT = "Noto Sans CJK SC, Noto Sans, sans-serif"

# Clean publication palette (high contrast on pure white background)
C_TEXT = "#0f172a"
C_SUB = "#475569"
C_MUTED = "#64748b"
C_GRID = "#e2e8f0"
C_BG_TINT = "#f8fafc"
C_RED = "#dc2626"
C_ORANGE = "#ea580c"
C_AMBER = "#d97706"
C_GRAY = "#94a3b8"
C_SLATE = "#64748b"
C_BLUE = "#2563eb"
C_BLUE_DARK = "#1d4ed8"
C_TEAL = "#0d9488"
C_TEAL_DARK = "#0f766e"
C_GREEN = "#059669"
C_GREEN_LIGHT = "#d1fae5"
C_PURPLE = "#7c3aed"


def wrap_html(w: int, h: int, svg_inner: str) -> str:
    return (
        f'<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        f'<style>html,body{{margin:0;padding:0;background:#ffffff;overflow:hidden;}}</style></head>\n'
        f'<body data-size="{w}x{h}">\n'
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="{FONT}">\n'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        f'{svg_inner}\n'
        f'</svg>\n</body></html>\n'
    )


# =============================================================================
# FIGURE 1: Overall Delta-m Waterfall (Architecture + Mechanism + Data)
# =============================================================================
def build_chart1() -> Tuple[str, int, int, str]:
    W, H = 1280, 696
    items = [
        ("未蒸馏 ViT-Small 冻结骨干 + 3 独立轻量头", "ImageNet-1k 初始底座 · 仅 NYUv2 795 图训头", -19.40, 81.9, C_GRAY, "蒸馏前起跑线"),
        ("3 教师原始特征直接 MSE 蒸馏（6,000 图 · 无归一化）→ 冻结", "SigLIP + DINOv2 + Depth-Anything-V2(24×24)", -18.89, 77.3, C_RED, "负迁移：分割反跌 -3.50"),
        ("3 教师精确方差归一化（PHI-S）蒸馏（6,000 图）→ 冻结", "精确正交归一化 + 双损失 + 多分辨率 · 0 冲突", -5.77, 92.1, C_AMBER, "相对无归一化 +13.12 pt"),
        ("6,000 图归一化底座冻结 + 顶层专属 LoRA (r=8)", "仅增 7.4 万参/任务 · 0 冲突 · 0 零样本漂移", -4.11, 93.5, C_ORANGE, "冻结保零样本高性价比方案"),
        ("未蒸馏 ViT-Small 传统硬共享联合微调", "无预蒸馏底座 · 3 任务等权联合微调", +0.10, 96.4, C_SLATE, "无开放词表零样本能力"),
        ("6,000 图归一化底座 + 热身与逐任务梯度归一化联合微调", "5 轮头热身 + 0.05× 低学习率解冻", +1.61, 98.7, C_BLUE, "首次单模型反超 3 套单任务"),
        ("60,000 室内偏重样本 · 3 教师 24×24 网格 → 冻结骨干", "10× 无标注扩容(70%室内+双裁剪) · 0 冲突", +2.63, 97.0, C_TEAL, "100% 冻结骨干即反超上限！"),
        ("60,000 样本 · 深度 48×48 高频 + DINOv2 中层对齐 → 冻结", "4× 深度空间密度 + 学生第 7 层对齐 · 0 冲突", +3.44, 98.5, C_TEAL_DARK, "冻结态再涨 +0.81 pt"),
        ("60,000 室内偏重样本 · 3 教师 24×24 网格 → 平衡联合微调", "25.68M / 35.03G（省 62.8% 参 / 55.8% 算力）", +7.01, 101.4, C_BLUE_DARK, "三任务全员保留率 >101%"),
        ("60,000 样本 · 深度 48×48 高频 + 中层对齐 → 平衡联合微调", "当前最强单模型 · 分割 62.85% / 深度 0.1190 / 法线 19.41°", +7.84, 103.1, C_GREEN, "全员 >103% · 全场最强"),
    ]

    padL, padR, padT, padB = 478, 248, 144, 56
    plotW = W - padL - padR
    rowH = 49
    minV, maxV = -23.0, 12.0

    def x_of(v: float) -> float:
        return padL + (v - minV) / (maxV - minV) * plotW

    x0 = x_of(0.0)
    parts: List[str] = []

    # Header
    parts.append(f'<text x="36" y="42" font-size="22" font-weight="700" fill="{C_TEXT}">统一多任务小模型综合收益演进（架构 · 机制 · 数据单变量归因）</text>')
    parts.append(f'<text x="36" y="68" font-size="13.5" fill="{C_SUB}">指标：NYUv2 三任务综合相对增幅 Δm（以「3 套独立单任务 ViT-Small 全参微调 69.00M / 79.24 GFLOPs」为 0.00% 标尺）；统一模型均为 25.68M / 35.03 GFLOPs</text>')

    # Legend row (cleanly spaced at y=86, well above padT=144)
    leg_items = [
        (36,  C_RED,       "无归一化负迁移"),
        (170, C_AMBER,     "6,000 图冻结 / 低秩"),
        (332, C_TEAL,      "60,000 样本冻结即反超（0冲突/0漂移）"),
        (600, C_BLUE_DARK, "平衡联合微调反超"),
        (745, C_GREEN,     "高频+中层对齐（当前最强）"),
    ]
    for lx, col, txt in leg_items:
        parts.append(f'<rect x="{lx}" y="84" width="13" height="13" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{lx + 19}" y="95" font-size="12" fill="{C_SUB}">{txt}</text>')

    # Positive gain background band
    parts.append(f'<rect x="{x0:.1f}" y="{padT - 8}" width="{W - padR - x0:.1f}" height="{len(items)*rowH + 8}" fill="#ecfdf5" opacity="0.55"/>')

    # Grid lines
    for t in (-20, -15, -10, -5, 0, 5, 10):
        x = x_of(t)
        is0 = (t == 0)
        parts.append(
            f'<line x1="{x:.1f}" y1="{padT - 8}" x2="{x:.1f}" y2="{padT + len(items)*rowH}" '
            f'stroke="{C_TEXT if is0 else C_GRID}" stroke-width="{1.8 if is0 else 1}" '
            f'{"stroke-dasharray=\"5 4\"" if is0 else ""}/>'
        )
        lbl = f"+{t}%" if t > 0 else f"{t}%"
        parts.append(
            f'<text x="{x:.1f}" y="{padT + len(items)*rowH + 20}" text-anchor="middle" '
            f'font-size="12" font-weight="{700 if is0 else 400}" fill="{C_TEXT if is0 else C_MUTED}">{lbl}</text>'
        )
    parts.append(f'<text x="{x0:.1f}" y="{padT - 16}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEXT}">3 套独立单任务上限 (0%)</text>')
    parts.append(f'<text x="{W - padR + 22}" y="{padT - 16}" font-size="12.5" font-weight="700" fill="{C_MUTED}">核心观察</text>')

    for idx, (label, sub, dm, worst, col, note) in enumerate(items):
        y = padT + idx * rowH
        if idx % 2 == 1:
            parts.append(f'<rect x="28" y="{y}" width="{W - 56}" height="{rowH}" rx="4" fill="{C_BG_TINT}" opacity="0.65"/>')
        if idx == 9:
            parts.append(f'<rect x="28" y="{y}" width="{W - 56}" height="{rowH}" rx="5" fill="{C_GREEN_LIGHT}" opacity="0.45"/>')

        fw = "700" if idx in (6, 7, 8, 9) else "500"
        parts.append(f'<text x="{padL - 14}" y="{y + 21}" text-anchor="end" font-size="13" font-weight="{fw}" fill="{C_TEXT}">{label}</text>')
        parts.append(f'<text x="{padL - 14}" y="{y + 38}" text-anchor="end" font-size="11" fill="{C_MUTED}">{sub}</text>')

        xv = x_of(dm)
        bx = min(x0, xv)
        bw = max(4.0, abs(xv - x0))
        parts.append(f'<rect x="{bx:.1f}" y="{y + 12}" width="{bw:.1f}" height="24" rx="4" fill="{col}"/>')

        sign = "+" if dm > 0 else ""
        if dm >= 0:
            parts.append(f'<text x="{xv + 7:.1f}" y="{y + 29}" text-anchor="start" font-size="13" font-weight="700" fill="{col if idx == 9 else C_TEXT}">{sign}{dm:.2f}%</text>')
        else:
            if xv - padL > 68:
                parts.append(f'<text x="{xv - 7:.1f}" y="{y + 29}" text-anchor="end" font-size="13" font-weight="700" fill="{col}">{dm:.2f}%</text>')
            else:
                parts.append(f'<text x="{xv + 9:.1f}" y="{y + 29}" text-anchor="start" font-size="12.5" font-weight="700" fill="#ffffff">{dm:.2f}%</text>')

        parts.append(f'<text x="{W - padR + 22}" y="{y + 22}" font-size="12" font-weight="{700 if idx in (1,6,9) else 500}" fill="{C_RED if idx == 1 else (C_GREEN if idx == 9 else C_SUB)}">{note}</text>')
        parts.append(f'<text x="{W - padR + 22}" y="{y + 38}" font-size="11" fill="{C_MUTED}">最差任务保留率 {worst:.1f}%</text>')

    parts.append(f'<text x="36" y="{H - 14}" font-size="11.5" fill="{C_MUTED}">评测统一口径：NYUv2 654 测试集，288×384 单尺度无测试增强，末轮权重；Δm 为分割 mIoU、深度 AbsRel、表面法线角误差三项相对增幅均值。</text>')
    return ("chart1_overall_waterfall_delta_m", W, H, wrap_html(W, H, "\n".join(parts)))


# =============================================================================
# FIGURE 2: 2x2 Per-Task & Zero-Shot Comparison
# =============================================================================
def build_chart2() -> Tuple[str, int, int, str]:
    W, H = 1360, 780
    parts: List[str] = []
    parts.append(f'<text x="36" y="40" font-size="22" font-weight="700" fill="{C_TEXT}">四大下游能力逐项实测对比：语义分割 · 单目深度 · 3D 法线 · 开放词表零样本</text>')
    parts.append(f'<text x="36" y="64" font-size="13.5" fill="{C_SUB}">红虚线 = 3 套独立单任务全参微调上限（69.00M / 79.24 GFLOPs）；所有统一单模型均为 25.68M / 35.03 GFLOPs（省 62.8% 参数 / 55.8% 算力）</text>')

    dense_models = [
        ("未蒸馏\n冻结", 50.18, 0.1739, 0.7427, 23.84, C_GRAY),
        ("无归一化\n冻结", 46.68, 0.1713, 0.7565, 22.74, C_RED),
        ("6千图PHI-S\n冻结", 56.73, 0.1463, 0.8109, 21.71, C_AMBER),
        ("6千图PHI-S\n平衡精调", 60.40, 0.1337, 0.8423, 20.26, C_BLUE),
        ("6万·24网格\n冻结", 60.70, 0.1275, 0.8512, 20.63, C_TEAL),
        ("6万·48+中层\n冻结", 60.80, 0.1265, 0.8541, 20.31, C_TEAL_DARK),
        ("6万·24网格\n平衡精调", 62.84, 0.1203, 0.8727, 19.72, C_BLUE_DARK),
        ("6万·48+中层\n平衡精调", 62.85, 0.1190, 0.8760, 19.41, C_GREEN),
    ]

    def draw_dense_panel(px: int, py: int, pw: int, ph: int, title: str, sub: str,
                         val_idx: int, ymin: float, ymax: float, ref_val: float,
                         ref_txt: str, fmt, ref_badge_pos: str, sub_idx: int | None = None,
                         label_inside_if_near_ref: bool = False):
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_BG_TINT}" stroke="{C_GRID}" stroke-width="1.2"/>')
        parts.append(f'<text x="{px + 18}" y="{py + 28}" font-size="15.5" font-weight="700" fill="{C_TEXT}">{title}</text>')
        parts.append(f'<text x="{px + 18}" y="{py + 47}" font-size="11.5" fill="{C_MUTED}">{sub}</text>')

        gl, gr, gt, gb = px + 56, px + pw - 20, py + 70, py + ph - 54
        gw, gh = gr - gl, gb - gt

        def y_of(v: float) -> float:
            return gt + gh * (1.0 - (v - ymin) / (ymax - ymin))

        for i in range(5):
            v = ymin + (ymax - ymin) * i / 4.0
            y = y_of(v)
            parts.append(f'<line x1="{gl}" y1="{y:.1f}" x2="{gr}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{gl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{C_MUTED}">{fmt(v)}</text>')

        # Reference dashed line (behind bars)
        yref = y_of(ref_val)
        parts.append(f'<line x1="{gl}" y1="{yref:.1f}" x2="{gr}" y2="{yref:.1f}" stroke="{C_RED}" stroke-width="1.7" stroke-dasharray="6 4"/>')

        # Bars
        slot = gw / len(dense_models)
        bw = min(40, slot * 0.56)
        for i, row in enumerate(dense_models):
            lbl, v = row[0], row[val_idx]
            col = row[5]
            cx = gl + slot * i + slot / 2.0
            yv = y_of(v)
            bh = gb - yv
            parts.append(f'<rect x="{cx - bw/2:.1f}" y="{yv:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            is_best = (i == len(dense_models) - 1)
            # If value label would collide with dashed reference line, put cleanly inside bar top in white
            if label_inside_if_near_ref and (0 < (yv - yref) < 20):
                parts.append(f'<text x="{cx:.1f}" y="{yv + 15:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">{fmt(v)}</text>')
            else:
                parts.append(f'<text x="{cx:.1f}" y="{yv - 6:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_GREEN if is_best else (C_RED if i == 1 else C_TEXT)}">{fmt(v)}</text>')

            if sub_idx is not None:
                parts.append(f'<text x="{cx:.1f}" y="{gb - 6:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#ffffff">δ1 {row[sub_idx]*100:.1f}</text>')
            lines = lbl.split("\n")
            parts.append(f'<text x="{cx:.1f}" y="{gb + 16}" text-anchor="middle" font-size="10.2" font-weight="{700 if is_best else 500}" fill="{C_TEXT}">{lines[0]}</text>')
            if len(lines) > 1:
                parts.append(f'<text x="{cx:.1f}" y="{gb + 31}" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">{lines[1]}</text>')

        # Reference badge drawn LAST in guaranteed open whitespace
        bw_badge = 186
        if ref_badge_pos == "left_above":
            bx_b, by_b = gl + 6, yref - 23
        elif ref_badge_pos == "right_above":
            bx_b, by_b = gr - bw_badge - 4, yref - 23
        else:  # top_right
            bx_b, by_b = gr - bw_badge - 4, gt + 4
        parts.append(f'<rect x="{bx_b:.1f}" y="{by_b:.1f}" width="{bw_badge}" height="19" rx="4" fill="#fef2f2" stroke="#fecaca" stroke-width="1"/>')
        parts.append(f'<text x="{bx_b + bw_badge/2:.1f}" y="{by_b + 13.5:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{C_RED}">{ref_txt}</text>')

    # Panel 1: Seg (badge placed on open left space above low 50.2% / 46.7% bars)
    draw_dense_panel(36, 84, 636, 324, "① 13 类语义分割 mIoU（↑ 越高越好）", "无归一化反跌 -3.50；6万样本冻结态即达 60.80% 反超单任务上限，精调达 62.85%",
                     1, 42.0, 66.5, 60.39, "红虚线：3套单任务上限 60.39%", lambda v: f"{v:.1f}%", "left_above")

    # Panel 2: Depth AbsRel (+ delta1 inside bar)
    draw_dense_panel(688, 84, 636, 324, "② 单目米制深度相对误差 AbsRel（↓ 越低越好；柱内为精度 δ1%）", "6万样本扩容直降至 0.1203，叠加 48×48 高频+中层后首次跌破 0.12 大关（0.1190 / δ1 87.6%）",
                     2, 0.105, 0.185, 0.1425, "红虚线：3套单任务上限 0.1425", lambda v: f"{v:.3f}", "right_above", sub_idx=3)

    # Panel 3: Surface Normal (badge placed cleanly in open top-right area; 19.7° inside bar top so never hits dashed line)
    draw_dense_panel(36, 424, 636, 324, "③ 3D 表面法线平均角误差（↓ 越低越好，当前仍无专用法线教师）", "6万样本打破 20° 壁垒（19.72°）；48×48 高频+中层在冻结与精调态均稳定再降 -0.31°~-0.32°",
                     4, 18.2, 24.8, 20.00, "红虚线：3套单任务上限 20.00°", lambda v: f"{v:.1f}°", "top_right", label_inside_if_near_ref=True)

    # Panel 4: Zero-Shot (CIFAR-10 & Pets-37, Frozen vs Fine-tuned drift)
    px, py, pw, ph = 688, 424, 636, 324
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_BG_TINT}" stroke="{C_GRID}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 18}" y="{py + 28}" font-size="15.5" font-weight="700" fill="{C_TEXT}">④ 开放词表零样本 Top-1 准确率（↑ 零下游分类训练）</text>')
    parts.append(f'<text x="{px + 18}" y="{py + 47}" font-size="11.5" fill="{C_MUTED}">实心柱 = 预蒸馏冻结态（0漂移）；虚框柱 = 无正则联合解冻微调后（暴露 -6~-9 pt 漂移）</text>')

    p4_leg = [
        (px + 54,  C_BLUE,   False, "CIFAR-10 冻结"),
        (px + 182, C_BLUE,   True,  "CIFAR-10 解冻后"),
        (px + 324, C_PURPLE, False, "Pets-37 冻结"),
        (px + 444, C_PURPLE, True,  "Pets-37 解冻后"),
    ]
    for lx4, col, dashed, txt in p4_leg:
        if not dashed:
            parts.append(f'<rect x="{lx4}" y="{py + 57}" width="11" height="11" rx="2" fill="{col}"/>')
        else:
            parts.append(f'<rect x="{lx4}" y="{py + 57}" width="11" height="11" rx="2" fill="#ffffff" stroke="{col}" stroke-width="1.6" stroke-dasharray="3 2"/>')
        parts.append(f'<text x="{lx4 + 16}" y="{py + 66}" font-size="10.8" fill="{C_SUB}">{txt}</text>')

    gl, gr, gt, gb = px + 52, px + pw - 20, py + 82, py + ph - 52
    gw, gh = gr - gl, gb - gt

    def y_zs(v: float) -> float:
        return gt + gh * (1.0 - v / 80.0)

    for t in (0, 20, 40, 60, 80):
        y = y_zs(t)
        parts.append(f'<line x1="{gl}" y1="{y:.1f}" x2="{gr}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{gl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{C_MUTED}">{t}%</text>')

    zs_stages = [
        ("直接MSE\n(无归一化)", 19.0, None, 2.8, None),
        ("6,000图\n精确PHI-S", 61.0, 54.1, 23.0, 22.4),
        ("60,000样本\n24×24扩容", 65.2, 59.1, 55.4, 54.7),
        ("60,000样本\n48高频+中层", 67.5, 58.2, 54.9, 52.6),
    ]
    gslot = gw / len(zs_stages)
    bw = 25
    gap = 4
    for i, (lbl, c10f, c10j, pf, pj) in enumerate(zs_stages):
        cx = gl + gslot * i + gslot / 2.0
        has_j = c10j is not None
        x1 = cx - (bw * 2 + gap * 1.5) if has_j else (cx - bw - gap * 1.5)
        x2 = x1 + bw + gap
        x3 = (x2 + bw + gap * 2) if has_j else (cx + gap * 1.5)
        x4 = x3 + bw + gap

        yc10f = y_zs(c10f)
        parts.append(f'<rect x="{x1:.1f}" y="{yc10f:.1f}" width="{bw}" height="{gb - yc10f:.1f}" rx="3" fill="{C_BLUE}"/>')
        parts.append(f'<text x="{x1 + bw/2:.1f}" y="{yc10f - 5:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_BLUE_DARK}">{c10f:.1f}</text>')

        if has_j:
            yc10j = y_zs(c10j)
            parts.append(f'<rect x="{x2:.1f}" y="{yc10j:.1f}" width="{bw}" height="{gb - yc10j:.1f}" rx="3" fill="#eff6ff" stroke="{C_BLUE}" stroke-width="1.6" stroke-dasharray="4 2"/>')
            parts.append(f'<text x="{x2 + bw/2:.1f}" y="{yc10j - 5:.1f}" text-anchor="middle" font-size="10" fill="{C_MUTED}">{c10j:.1f}</text>')

        ypf = y_zs(pf)
        parts.append(f'<rect x="{x3:.1f}" y="{ypf:.1f}" width="{bw}" height="{gb - ypf:.1f}" rx="3" fill="{C_PURPLE}"/>')
        parts.append(f'<text x="{x3 + bw/2:.1f}" y="{ypf - 5:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_PURPLE}">{pf:.1f}</text>')

        if has_j:
            ypj = y_zs(pj)
            parts.append(f'<rect x="{x4:.1f}" y="{ypj:.1f}" width="{bw}" height="{gb - ypj:.1f}" rx="3" fill="#f5f3ff" stroke="{C_PURPLE}" stroke-width="1.6" stroke-dasharray="4 2"/>')
            parts.append(f'<text x="{x4 + bw/2:.1f}" y="{ypj - 5:.1f}" text-anchor="middle" font-size="10" fill="{C_MUTED}">{pj:.1f}</text>')

        lines = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{gb + 16}" text-anchor="middle" font-size="11" font-weight="600" fill="{C_TEXT}">{lines[0]}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{gb + 31}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">{lines[1]}</text>')

    parts.append(f'<text x="36" y="{H - 12}" font-size="11.5" fill="{C_MUTED}">注：Pets-37 随机猜测为 2.7%、SigLIP 教师上限 96.8%；60,000 样本扩容后 Pets-37 从 23.0% 跃升至 55.4%（2.41×），相对无归一化提升 19.8×。</text>')
    return ("chart2_four_capabilities_comparison", W, H, wrap_html(W, H, "\n".join(parts)))


# =============================================================================
# FIGURE 3: Mechanism Training Curves (Grad Ratio + DINOv2 R2 + Pets-37 Climb)
# =============================================================================
def build_chart3() -> Tuple[str, int, int, str]:
    W, H = 1360, 526
    parts: List[str] = []
    parts.append(f'<text x="36" y="40" font-size="22" font-weight="700" fill="{C_TEXT}">核心机制验证训练曲线：精确方差归一化（PHI-S）消除百倍梯度霸权</text>')
    parts.append(f'<text x="36" y="64" font-size="13.5" fill="{C_SUB}">左至右展示 6,000 无标注图 × 8 轮逐轮演化（「原始直接 MSE」vs「精确 PHI-S 归一化」），并衔接 60,000 样本扩容 15 轮最终跃升点</text>')

    # Precisely positioned 4-item legend (100% fits inside 1360px with 36px margin)
    leg = [
        (36,   C_RED,   True,  "3 教师原始特征直接 MSE（6千图 · 无归一化）"),
        (368,  C_BLUE,  False, "3 教师精确 PHI-S 归一化（6千图）"),
        (648,  C_TEAL,  False, "6万样本扩容 · 24×24 网格（15轮）"),
        (955,  C_GREEN, False, "6万样本 · 48×48 高频 + 中层对齐（15轮）"),
    ]
    for lx, col, dashed, txt in leg:
        if dashed:
            parts.append(f'<line x1="{lx}" y1="88" x2="{lx + 24}" y2="88" stroke="{col}" stroke-width="3" stroke-dasharray="6 3"/>')
        else:
            parts.append(f'<line x1="{lx}" y1="88" x2="{lx + 24}" y2="88" stroke="{col}" stroke-width="3"/>')
        parts.append(f'<text x="{lx + 30}" y="92" font-size="12" font-weight="500" fill="{C_TEXT}">{txt}</text>')

    epochs = list(range(1, 9))

    # --- Panel A: Gradient Ratio (Log Scale) ---
    px, py, pw, ph = 36, 112, 418, 378
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_BG_TINT}" stroke="{C_GRID}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 16}" y="{py + 28}" font-size="14.5" font-weight="700" fill="{C_TEXT}">① 跨教师梯度最大/最小倍比（对数纵轴）</text>')
    parts.append(f'<text x="{px + 16}" y="{py + 46}" font-size="11" fill="{C_MUTED}">倍比越接近 1× 越均衡；无归一化最高飙至 981×</text>')

    gl, gr, gt, gb = px + 54, px + pw - 22, py + 68, py + ph - 52
    gw, gh = gr - gl, gb - gt
    minL, maxL = -0.1, 3.25

    def xa(ep: int) -> float:
        return gl + (ep - 1) / 7.0 * gw

    def ya(v: float) -> float:
        return gt + gh * (1.0 - (math.log10(max(0.8, v)) - minL) / (maxL - minL))

    # Healthy zone band + badge placed cleanly above 3x line (between 5x and 10x)
    parts.append(f'<rect x="{gl}" y="{ya(2.5):.1f}" width="{gw}" height="{ya(1.0) - ya(2.5):.1f}" fill="{C_GREEN_LIGHT}" opacity="0.7"/>')
    parts.append(f'<rect x="{gr - 134}" y="{ya(8.0):.1f}" width="130" height="19" rx="4" fill="#ecfdf5" stroke="#a7f3d0"/>')
    parts.append(f'<text x="{gr - 69}" y="{ya(8.0) + 13.5:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_GREEN}">绿区：健康平衡 (&lt;2.5×)</text>')

    for t in (1, 3, 10, 100, 1000):
        y = ya(t)
        parts.append(f'<line x1="{gl}" y1="{y:.1f}" x2="{gr}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{gl - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{C_MUTED}">{t}×</text>')
    for ep in epochs:
        parts.append(f'<text x="{xa(ep):.1f}" y="{gb + 18}" text-anchor="middle" font-size="11" fill="{C_MUTED}">{ep}轮</text>')

    raw_g = [899.59, 847.18, 727.09, 440.36, 742.44, 980.84, 527.27, 581.69]
    phi_g = [1.82, 1.69, 1.63, 2.00, 1.99, 1.94, 1.98, 2.07]
    parts.append(f'<line x1="{gl}" y1="{ya(1.39):.1f}" x2="{gr}" y2="{ya(1.39):.1f}" stroke="{C_TEAL}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{gl}" y="{gb + 38}" font-size="10.5" font-weight="600" fill="{C_TEAL_DARK}">青虚线：6万样本末轮进一步降至 1.39× / 1.58×</text>')

    parts.append(f'<polyline points="{" ".join(f"{xa(e):.1f},{ya(v):.1f}" for e,v in zip(epochs, raw_g))}" fill="none" stroke="{C_RED}" stroke-width="2.6" stroke-dasharray="6 3"/>')
    parts.append(f'<polyline points="{" ".join(f"{xa(e):.1f},{ya(v):.1f}" for e,v in zip(epochs, phi_g))}" fill="none" stroke="{C_BLUE}" stroke-width="2.8"/>')
    for e, vr, vp in zip(epochs, raw_g, phi_g):
        parts.append(f'<circle cx="{xa(e):.1f}" cy="{ya(vr):.1f}" r="4" fill="{C_RED}" stroke="#fff" stroke-width="1.2"/>')
        parts.append(f'<circle cx="{xa(e):.1f}" cy="{ya(vp):.1f}" r="4" fill="{C_BLUE}" stroke="#fff" stroke-width="1.2"/>')
        if e in (1, 4, 6, 8):
            parts.append(f'<text x="{xa(e):.1f}" y="{ya(vr) - 9:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_RED}">{round(vr)}×</text>')
            if e == 1:
                parts.append(f'<text x="{xa(e) + 6:.1f}" y="{ya(vp) - 9:.1f}" text-anchor="start" font-size="10.5" font-weight="700" fill="{C_BLUE_DARK}">{vp:.2f}×</text>')
            else:
                parts.append(f'<text x="{xa(e):.1f}" y="{ya(vp) - 9:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_BLUE_DARK}">{vp:.2f}×</text>')

    # --- Panel B: DINOv2 Global R2 ---
    px, py, pw, ph = 472, 112, 418, 378
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_BG_TINT}" stroke="{C_GRID}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 16}" y="{py + 28}" font-size="14.5" font-weight="700" fill="{C_TEXT}">② DINOv2 全局表征重建保真度 R² (↑)</text>')
    parts.append(f'<text x="{px + 16}" y="{py + 46}" font-size="11" fill="{C_MUTED}">无归一化被深度梯度压死；精确归一化与扩容大幅拉升</text>')

    gl, gr, gt, gb = px + 48, px + pw - 20, py + 68, py + ph - 52
    splitB = gl + 234
    gh = gb - gt

    def xb(ep: int) -> float:
        return gl + (ep - 1) / 7.0 * (splitB - gl - 14)

    def yb(v: float) -> float:
        return gt + gh * (1.0 - v / 0.62)

    parts.append(f'<rect x="{splitB}" y="{gt}" width="{gr - splitB}" height="{gh}" rx="4" fill="#ecfdf5" opacity="0.7"/>')
    parts.append(f'<line x1="{splitB}" y1="{gt}" x2="{splitB}" y2="{gb}" stroke="{C_GRID}" stroke-width="1.3" stroke-dasharray="4 3"/>')
    for t in (0.0, 0.15, 0.30, 0.45, 0.60):
        y = yb(t)
        parts.append(f'<line x1="{gl}" y1="{y:.1f}" x2="{gr}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{gl - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{C_MUTED}">{t:.2f}</text>')
    for ep in (1, 3, 5, 8):
        parts.append(f'<text x="{xb(ep):.1f}" y="{gb + 18}" text-anchor="middle" font-size="11" fill="{C_MUTED}">{ep}轮</text>')

    raw_d = [0.0389, 0.0597, 0.0880, 0.1023, 0.1228, 0.1346, 0.1409, 0.1432]
    phi_d = [0.2256, 0.2814, 0.3259, 0.3508, 0.3701, 0.3841, 0.3905, 0.3920]
    parts.append(f'<polyline points="{" ".join(f"{xb(e):.1f},{yb(v):.1f}" for e,v in zip(epochs, raw_d))}" fill="none" stroke="{C_RED}" stroke-width="2.6" stroke-dasharray="6 3"/>')
    parts.append(f'<polyline points="{" ".join(f"{xb(e):.1f},{yb(v):.1f}" for e,v in zip(epochs, phi_d))}" fill="none" stroke="{C_BLUE}" stroke-width="2.8"/>')
    for e, vr, vp in zip(epochs, raw_d, phi_d):
        parts.append(f'<circle cx="{xb(e):.1f}" cy="{yb(vr):.1f}" r="3.6" fill="{C_RED}"/>')
        parts.append(f'<circle cx="{xb(e):.1f}" cy="{yb(vp):.1f}" r="3.8" fill="{C_BLUE}" stroke="#fff" stroke-width="1.1"/>')
    parts.append(f'<text x="{xb(8):.1f}" y="{yb(0.1432) - 8:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{C_RED}">0.143</text>')
    parts.append(f'<text x="{xb(8):.1f}" y="{yb(0.3920) - 9:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{C_BLUE_DARK}">0.392 (2.74×)</text>')

    bx1, bx2, bwB = splitB + 16, splitB + 70, 38
    parts.append(f'<rect x="{bx1}" y="{yb(0.5296):.1f}" width="{bwB}" height="{gb - yb(0.5296):.1f}" rx="4" fill="{C_TEAL}"/>')
    parts.append(f'<text x="{bx1 + bwB/2:.1f}" y="{yb(0.5296) - 6:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{C_TEAL_DARK}">0.530</text>')
    parts.append(f'<text x="{bx1 + bwB/2:.1f}" y="{gb + 18}" text-anchor="middle" font-size="10" font-weight="600" fill="{C_TEXT}">6万·24</text>')

    parts.append(f'<rect x="{bx2}" y="{yb(0.5136):.1f}" width="{bwB}" height="{gb - yb(0.5136):.1f}" rx="4" fill="{C_GREEN}"/>')
    parts.append(f'<text x="{bx2 + bwB/2:.1f}" y="{yb(0.5136) - 6:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{C_GREEN}">0.514</text>')
    parts.append(f'<text x="{bx2 + bwB/2:.1f}" y="{gb + 18}" text-anchor="middle" font-size="10" font-weight="600" fill="{C_TEXT}">6万·48</text>')
    parts.append(f'<text x="{gl}" y="{gb + 38}" font-size="10.5" fill="{C_MUTED}">6万·48方案另新增 DINOv2 中层对齐（R² = 0.491）</text>')

    # --- Panel C: Pets-37 Zero-Shot Climb ---
    px, py, pw, ph = 908, 112, 416, 378
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_BG_TINT}" stroke="{C_GRID}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 16}" y="{py + 28}" font-size="14.5" font-weight="700" fill="{C_TEXT}">③ 37 类零样本 Pets-37 爬升曲线 (%)</text>')
    parts.append(f'<text x="{px + 16}" y="{py + 46}" font-size="11" fill="{C_MUTED}">6千图末轮仍在陡升 → 6万样本扩容一举翻倍至 55.4%</text>')

    gl, gr, gt, gb = px + 48, px + pw - 20, py + 68, py + ph - 52
    splitC = gl + 210
    gh = gb - gt

    def xc(ep: int) -> float:
        return gl + (ep - 1) / 7.0 * (splitC - gl - 14)

    def yc(v: float) -> float:
        return gt + gh * (1.0 - v / 65.0)

    parts.append(f'<rect x="{splitC}" y="{gt}" width="{gr - splitC}" height="{gh}" rx="4" fill="#ecfdf5" opacity="0.7"/>')
    parts.append(f'<line x1="{splitC}" y1="{gt}" x2="{splitC}" y2="{gb}" stroke="{C_GRID}" stroke-width="1.3" stroke-dasharray="4 3"/>')
    for t in (0, 15, 30, 45, 60):
        y = yc(t)
        parts.append(f'<line x1="{gl}" y1="{y:.1f}" x2="{gr}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{gl - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{C_MUTED}">{t}%</text>')
    for ep in (1, 4, 8):
        parts.append(f'<text x="{xc(ep):.1f}" y="{gb + 18}" text-anchor="middle" font-size="11" fill="{C_MUTED}">{ep}轮</text>')

    raw_p = [(1, 2.3), (4, 2.9), (8, 2.8)]
    phi_p = [(1, 4.9), (4, 15.7), (8, 23.0)]
    parts.append(f'<polyline points="{" ".join(f"{xc(e):.1f},{yc(v):.1f}" for e,v in raw_p)}" fill="none" stroke="{C_RED}" stroke-width="2.6" stroke-dasharray="6 3"/>')
    parts.append(f'<polyline points="{" ".join(f"{xc(e):.1f},{yc(v):.1f}" for e,v in phi_p)}" fill="none" stroke="{C_BLUE}" stroke-width="2.8"/>')
    for e, v in raw_p:
        parts.append(f'<circle cx="{xc(e):.1f}" cy="{yc(v):.1f}" r="4" fill="{C_RED}"/>')
        if e == 4:
            parts.append(f'<text x="{xc(e):.1f}" y="{yc(v) - 8:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_RED}">{v:.1f}%</text>')
        elif e == 8:
            parts.append(f'<text x="{xc(e):.1f}" y="{yc(v) - 8:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_RED}">{v:.1f}%</text>')
    parts.append(f'<text x="{xc(1) + 22:.1f}" y="{yc(2.3) - 6:.1f}" text-anchor="start" font-size="10.5" font-weight="700" fill="{C_RED}">2.3%</text>')
    for e, v in phi_p:
        parts.append(f'<circle cx="{xc(e):.1f}" cy="{yc(v):.1f}" r="4.5" fill="{C_BLUE}" stroke="#fff" stroke-width="1.2"/>')
        parts.append(f'<text x="{xc(e):.1f}" y="{yc(v) - 10:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_BLUE_DARK}">{v:.1f}%</text>')

    xm, xf = splitC + 36, gr - 26
    parts.append(f'<line x1="{xc(8):.1f}" y1="{yc(23.0):.1f}" x2="{xm:.1f}" y2="{yc(42.9):.1f}" stroke="{C_TEAL}" stroke-width="1.6" stroke-dasharray="3 3" opacity="0.65"/>')
    parts.append(f'<polyline points="{xm:.1f},{yc(42.9):.1f} {xf:.1f},{yc(55.4):.1f}" fill="none" stroke="{C_TEAL}" stroke-width="3"/>')
    parts.append(f'<polyline points="{xm:.1f},{yc(45.8):.1f} {xf:.1f},{yc(54.9):.1f}" fill="none" stroke="{C_GREEN}" stroke-width="3" stroke-dasharray="6 3"/>')
    for x, v, col, dy in [(xm, 42.9, C_TEAL_DARK, 17), (xf, 55.4, C_TEAL_DARK, -10), (xm, 45.8, C_GREEN, -10), (xf, 54.9, C_GREEN, 17)]:
        parts.append(f'<circle cx="{x:.1f}" cy="{yc(v):.1f}" r="4.5" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        parts.append(f'<text x="{x:.1f}" y="{yc(v) + dy:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{col}">{v:.1f}%</text>')
    parts.append(f'<text x="{xm:.1f}" y="{gb + 18}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">7.5轮</text>')
    parts.append(f'<text x="{xf:.1f}" y="{gb + 18}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_TEXT}">15轮</text>')
    parts.append(f'<text x="{gl}" y="{gb + 38}" font-size="10.5" fill="{C_MUTED}">随机猜测 2.7% · SigLIP 教师上限 96.8%</text>')

    parts.append(f'<text x="36" y="{H - 12}" font-size="11.5" fill="{C_MUTED}">结论：无归一化导致单教师垄断、语义表征崩溃；精确 PHI-S 稳定释放多专家协同，且 60,000 样本扩容将全部表征推至新台阶。</text>')
    return ("chart3_mechanism_training_curves", W, H, wrap_html(W, H, "\n".join(parts)))


# =============================================================================
# FIGURE 4: 60k 15-Epoch Loss Curve + Single-Variable Attribution Step Chart
# =============================================================================
def build_chart4() -> Tuple[str, int, int, str]:
    W, H = 1360, 560
    parts: List[str] = []
    parts.append(f'<text x="36" y="40" font-size="22" font-weight="700" fill="{C_TEXT}">数据规模与特征粒度升级：60,000 样本收敛曲线与单变量净增益拆解</text>')
    parts.append(f'<text x="36" y="64" font-size="13.5" fill="{C_SUB}">左：60,000 室内偏重样本（70% 室内 + 2 视角裁剪，零测试泄漏）× 15 轮训练损失；右：严格剥离「10 倍数据扩容」与「48×48 高频+中层对齐」的净增幅</text>')

    # --- Left Panel: 60k Loss Curve ---
    px, py, pw, ph = 36, 86, 742, 432
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_BG_TINT}" stroke="{C_GRID}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 18}" y="{py + 28}" font-size="15.5" font-weight="700" fill="{C_TEXT}">① 60,000 样本 × 15 轮（14,040 步）无标注预蒸馏损失收敛曲线</text>')

    parts.append(f'<line x1="{px + 20}" y1="{py + 50}" x2="{px + 44}" y2="{py + 50}" stroke="{C_BLUE}" stroke-width="3"/>')
    parts.append(f'<text x="{px + 50}" y="{py + 54}" font-size="12" font-weight="500" fill="{C_TEXT}">60,000 样本 · 3 教师 24×24 几何网格（基础扩容）</text>')
    parts.append(f'<line x1="{px + 378}" y1="{py + 50}" x2="{px + 402}" y2="{py + 50}" stroke="{C_GREEN}" stroke-width="3" stroke-dasharray="6 3"/>')
    parts.append(f'<text x="{px + 408}" y="{py + 54}" font-size="12" font-weight="500" fill="{C_TEXT}">60,000 样本 · 深度 48×48 高频 + DINOv2 中层对齐</text>')

    gl, gr, gt, gb = px + 56, px + pw - 22, py + 72, py + ph - 58
    gw, gh = gr - gl, gb - gt

    loss24 = [0.5081,0.3726,0.3402,0.3212,0.3089,0.2985,0.2905,0.3337,0.3115,0.2984,0.2895,0.2819,0.2756,0.2702,0.2898,0.2746,0.2670,0.2617,0.2579,0.2545,0.2515,0.2491,0.2724,0.2643,0.2606,0.2576,0.2560,0.2549,0.2541,0.2535]
    loss48 = [0.5004,0.3677,0.3367,0.3198,0.3071,0.2977,0.2906,0.3283,0.3075,0.2962,0.2872,0.2808,0.2752,0.2704,0.2874,0.2749,0.2679,0.2627,0.2594,0.2564,0.2538,0.2510,0.2712,0.2642,0.2604,0.2580,0.2569,0.2556,0.2549,0.2547]
    steps = [468 * (i + 1) for i in range(30)]
    minY, maxY = 0.22, 0.54

    def xl(i: float) -> float:
        return gl + (i / 29.0) * gw

    def yl(v: float) -> float:
        return gt + gh * (1.0 - (v - minY) / (maxY - minY))

    for s, e, lbl, alt in [(0, 6.5, "前半库 30,000 样本", False), (6.5, 13.5, "后半库 30,000 样本", True),
                           (13.5, 21.5, "前半库低学习率退火", False), (21.5, 29, "后半库低学习率退火", True)]:
        x1, x2 = xl(s), xl(e)
        if alt:
            parts.append(f'<rect x="{x1:.1f}" y="{gt}" width="{x2 - x1:.1f}" height="{gh}" fill="#eff6ff" opacity="0.75"/>')
        parts.append(f'<text x="{(x1 + x2)/2:.1f}" y="{gt + 16}" text-anchor="middle" font-size="11" font-weight="600" fill="{C_MUTED}">{lbl}</text>')

    for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        y = yl(t)
        parts.append(f'<line x1="{gl}" y1="{y:.1f}" x2="{gr}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{gl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{C_MUTED}">{t:.2f}</text>')

    for idx in (0, 6, 13, 21, 29):
        x = xl(idx)
        ep_s = f"{(idx+1)/2:.1f}".replace(".0", "")
        parts.append(f'<text x="{x:.1f}" y="{gb + 18}" text-anchor="middle" font-size="11" fill="{C_TEXT}">第 {ep_s} 轮</text>')
        parts.append(f'<text x="{x:.1f}" y="{gb + 34}" text-anchor="middle" font-size="10" fill="{C_MUTED}">{steps[idx]} 步</text>')

    parts.append(f'<polyline points="{" ".join(f"{xl(i):.1f},{yl(v):.1f}" for i,v in enumerate(loss24))}" fill="none" stroke="{C_BLUE}" stroke-width="2.6" stroke-linejoin="round"/>')
    parts.append(f'<polyline points="{" ".join(f"{xl(i):.1f},{yl(v):.1f}" for i,v in enumerate(loss48))}" fill="none" stroke="{C_GREEN}" stroke-width="2.6" stroke-dasharray="6 3" stroke-linejoin="round"/>')
    for i in range(30):
        parts.append(f'<circle cx="{xl(i):.1f}" cy="{yl(loss24[i]):.1f}" r="2.8" fill="{C_BLUE}"/>')
        parts.append(f'<circle cx="{xl(i):.1f}" cy="{yl(loss48[i]):.1f}" r="2.8" fill="{C_GREEN}"/>')

    parts.append(f'<text x="{xl(7) + 8:.1f}" y="{yl(0.3337) - 10:.1f}" font-size="11" fill="{C_SUB}">切入未见过的新半库 → 短暂回弹后持续下降</text>')
    parts.append(f'<text x="{xl(29):.1f}" y="{yl(0.2535) - 16:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="{C_BLUE_DARK}">末轮收敛：0.2535 / 0.2547</text>')

    # --- Right Panel: Single-Variable Attribution Grouped Step Chart ---
    px, py, pw, ph = 798, 86, 526, 432
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_BG_TINT}" stroke="{C_GRID}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 18}" y="{py + 28}" font-size="15.5" font-weight="700" fill="{C_TEXT}">② 单变量净增益拆解（相对 3 套单任务 Δm）</text>')

    parts.append(f'<rect x="{px + 20}" y="{py + 44}" width="12" height="12" rx="3" fill="{C_TEAL}"/>')
    parts.append(f'<text x="{px + 37}" y="{py + 54}" font-size="12" fill="{C_TEXT}">100% 冻结骨干（0冲突/0漂移）</text>')
    parts.append(f'<rect x="{px + 245}" y="{py + 44}" width="12" height="12" rx="3" fill="{C_BLUE_DARK}"/>')
    parts.append(f'<text x="{px + 262}" y="{py + 54}" font-size="12" fill="{C_TEXT}">平衡联合微调</text>')

    gl, gr, gt, gb = px + 54, px + pw - 20, py + 74, py + ph - 122
    gw, gh = gr - gl, gb - gt
    minD, maxD = -8.0, 10.0

    def yd(v: float) -> float:
        return gt + gh * (1.0 - (v - minD) / (maxD - minD))

    y0 = yd(0.0)
    for t in (-6, -3, 0, 3, 6, 9):
        y = yd(t)
        is0 = (t == 0)
        parts.append(f'<line x1="{gl}" y1="{y:.1f}" x2="{gr}" y2="{y:.1f}" stroke="{C_TEXT if is0 else C_GRID}" stroke-width="{1.6 if is0 else 1}" {"stroke-dasharray=\"5 3\"" if is0 else ""}/>')
        parts.append(f'<text x="{gl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" font-weight="{700 if is0 else 400}" fill="{C_TEXT if is0 else C_MUTED}">{"+" if t>0 else ""}{t}%</text>')

    groups = [
        ("6,000 图基准\n精确 PHI-S", -5.77, +1.61, "", ""),
        ("+ 数据扩容 10 倍\n60,000 室内偏重", +2.63, +7.01, "冻结 +8.40 pt", "精调 +5.40 pt"),
        ("+ 48×48 高频\n& DINOv2 中层", +3.44, +7.84, "冻结 +0.81 pt", "精调 +0.83 pt"),
    ]
    gslot = gw / 3.0
    bw = 42
    gap = 10
    for i, (lbl, vf, vj, df, dj) in enumerate(groups):
        cx = gl + gslot * i + gslot / 2.0
        xf = cx - bw - gap / 2.0
        xj = cx + gap / 2.0

        yf = yd(vf)
        bf_y, bf_h = (yf, y0 - yf) if vf >= 0 else (y0, yf - y0)
        col_f = C_AMBER if vf < 0 else (C_TEAL_DARK if i == 2 else C_TEAL)
        parts.append(f'<rect x="{xf:.1f}" y="{bf_y:.1f}" width="{bw}" height="{bf_h:.1f}" rx="4" fill="{col_f}"/>')
        parts.append(f'<text x="{xf + bw/2:.1f}" y="{(yf - 6) if vf >= 0 else (yf + 15):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{col_f}">{"+" if vf>0 else ""}{vf:.2f}%</text>')

        yj = yd(vj)
        col_j = C_GREEN if i == 2 else (C_BLUE_DARK if i == 1 else C_BLUE)
        parts.append(f'<rect x="{xj:.1f}" y="{yj:.1f}" width="{bw}" height="{y0 - yj:.1f}" rx="4" fill="{col_j}"/>')
        parts.append(f'<text x="{xj + bw/2:.1f}" y="{yj - 6:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{col_j}">+{vj:.2f}%</text>')

        lines = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{gb + 18}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_TEXT}">{lines[0]}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{gb + 34}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">{lines[1]}</text>')
        if df:
            # Stacked cleanly in 2 rows -> zero horizontal collision!
            parts.append(f'<text x="{cx:.1f}" y="{gb + 51}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_TEAL_DARK}">{df}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{gb + 66}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_BLUE_DARK if i == 1 else C_GREEN}">{dj}</text>')

    parts.append(f'<rect x="{px + 18}" y="{py + ph - 44}" width="{pw - 36}" height="32" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
    parts.append(f'<text x="{px + pw/2}" y="{py + ph - 24}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_TEAL_DARK}">扩容全面拉升 4 能力；48×48 高频+中层精准补强几何（法线稳定 -0.31°~-0.32°）</text>')

    parts.append(f'<text x="36" y="{H - 12}" font-size="11.5" fill="{C_MUTED}">两项 60,000 样本预蒸馏共享完全一致的离线特征库、窗口调度与下游评测协议，确保高频与中层增益 100% 可单变量归因。</text>')
    return ("chart4_scale_60k_loss_and_attribution", W, H, wrap_html(W, H, "\n".join(parts)))


def audit_no_codenames(name: str, html: str) -> None:
    patterns = [
        r'\bE[0-4]\b', r'E[0-4]_', r'\bP0\b', r'P0_', r'\bA0[ab]\b', r'\bB0\b', r'\bC0\b',
        r'\bv0\b', r'\bv1\b', r'\bv1\.[0-9][a-z]?\b', r'v1_[0-9]',
        r'\bM[0-5][ab]?\b', r'Phase\s*[0-2]', r'Session\s*[1-5]', r'Wave\s*[1-2]',
        r'\bs1\b', r'\bs2[ab]?\b', r'\bs3\b', r'\bs5\b', r'3×ST', r'3xST', r'3T@', r'HR48',
        r'\bDay\s*[1-7]\b',
    ]
    hits = []
    for p in patterns:
        for m in re.finditer(p, html, re.IGNORECASE):
            hits.append((p, m.group(0), html[max(0, m.start()-15):min(len(html), m.end()+15)]))
    if hits:
        print(f"ERROR: Codename detected in {name}: {hits}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    builders = [build_chart1, build_chart2, build_chart3, build_chart4]
    for fn in builders:
        name, w, h, html = fn()
        audit_no_codenames(name, html)
        html_path = SRC_DIR / f"{name}.html"
        png_path = OUT_DIR / f"{name}.png"
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={w},{h}",
            f"--screenshot={png_path}",
            f"file://{html_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Rendered {png_path} ({w}x{h} @2x = {w*2}x{h*2}px) [0 codenames]")


if __name__ == "__main__":
    main()
