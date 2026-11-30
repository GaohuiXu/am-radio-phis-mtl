#!/usr/bin/env python3
"""生成 M2 的三张图的 HTML 源（M2_retention / M2_val_loss / M2a_lineage），风格与 M1_*.html 一致。

数字出处：exp/multitask_distill/M2_训练配方与容量.md（M2a、M2b-2、M2b-3），
服务器 <v0-server-root>/runs/multitask_distill/m2/ 下的 summary_{m2b2,m2b3}_test.json 与各 run 的 results.csv。
改完重画：python3 make_M2_html.py && bash render.sh（render.sh 会连 M1 一起重画）。
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent

INK = "#0b0b0b"
INK2 = "#52514e"
MUTE = "#898781"
FAINT = "#e1e0d9"
ORANGE = "#eb6834"
LIGHT = "#c3c2b7"
DARK = "#52514e"


def head(w, h, title, sub):
    return (
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8"><style>body{margin:0;background:#fff}</style></head>\n'
        f'<body data-size="{w}x{h}">\n'
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        'font-family="Noto Sans CJK SC, sans-serif">\n'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        f'<text x="40" y="44" font-size="20" font-weight="500" fill="{INK}">{title}</text>\n'
        f'<text x="40" y="72" font-size="14" fill="{INK2}">{sub}</text>\n'
    )


def text(x, y, s, size=12, fill=INK, anchor="start", weight=400):
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>{s}</text>\n'


def line(x1, y1, x2, y2, stroke, w=1, dash=None, opacity=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' stroke-opacity="{opacity}"' if opacity else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"{d}{o}/>\n'


def poly(pts, stroke, w=2.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{w}" '
            f'stroke-linejoin="round" stroke-linecap="round"{d}/>\n')


def dot(x, y, r, fill):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="2"/>\n'


def foot(lines, y0=462, step=18):
    out = ""
    for i, s in enumerate(lines):
        out += text(40, y0 + i * step, s, 12, MUTE)
    return out


# ---------------------------------------------------------------- 图 1 保留率
def fig_retention():
    W, H = 1000, 540
    rows = ["检测 box AP", "分割 mask AP", "姿态 pose AP", "深度 δ1", "深度 AbsRel（取倒数）"]
    ys = [150, 205, 260, 315, 370]
    panels = [
        (250, "M1 基线（3 seed 均值）", MUTE, [86.1, 88.6, 97.9, 95.3, 86.6],
         "最小项 86.1%（box）｜Δm −6.02%"),
        (490, "M2b-2 任务权重", ORANGE, [95.4, 96.2, 85.9, 99.9, 99.5],
         "最小项 85.9%（pose）｜Δm −6.02%"),
        (730, "M2b-3 新头热身", DARK, [87.8, 90.2, 96.4, 95.1, 86.3],
         "最小项 86.3%（AbsRel）｜Δm −6.10%"),
    ]
    pw = 210
    lo, hi = 83.0, 100.0

    s = head(W, H, "M2 · 三个配方的逐任务保留率（seed 0 配对）",
             "保留率 = 三头学生 / 同配方单任务学生（同 seed 配对，AbsRel 取倒数）；虚线为 95% 判据；COCO val2017 / NYUv2 test")
    for L, name, color, vals, cap in panels:
        s += f'<circle cx="{L+5}" cy="107" r="5" fill="{color}"/>\n'
        s += text(L + 16, 112, name, 14, INK, "start", 500)
        # 纵向刻度
        for g in (85, 90, 95, 100):
            gx = L + 8 + (g - lo) / (hi - lo) * (pw - 16)
            if g != 95:
                s += line(gx, 132, gx, 384, FAINT, 1)
            s += text(gx, 400, f"{g}%", 10, MUTE, "middle")
        xc = L + 8 + (95 - lo) / (hi - lo) * (pw - 16)
        s += line(xc, 130, xc, 386, INK2, 1.5, "5 4")
        for i, v in enumerate(vals):
            y = ys[i]
            x = L + 8 + (v - lo) / (hi - lo) * (pw - 16)
            s += dot(x, y, 6, color)
            if v >= 97.5:
                s += text(x - 9, y + 4, f"{v:.1f}%", 12, INK, "end")
            elif v >= 95 or v <= 88.5:
                s += text(x + 9, y + 4, f"{v:.1f}%", 12, INK, "start")
            else:
                s += text(x - 9, y + 4, f"{v:.1f}%", 12, INK, "end")
        s += text(L, 428, cap, 12, INK2)
    for i, lab in enumerate(rows):
        s += text(236, ys[i] + 5, lab, 15, INK, "end")
    s += foot([
        "三头学生：seg + pose + depth 三个头共享 yolo26s 0–22 层（14.78 M 参数、67.5 GFLOPs@640）；单任务学生：同初始化、同训练池、同教师标签、同训练预算。",
        "M1 为 3 个 seed 均值（seed 间标准差 ≤ 0.2 个点）；M2b-2、M2b-3 是 seed 0 诊断，取值时与该 seed 的单任务对照配对。",
        "M2b-2 把 box、mask、深度拉回线上，代价是 pose 从 97.9% 掉到 85.9%；M2b-3 只换回 seg 的 1.5 个点。两个配方的 Δm 都与 M1 持平，伤害总量没变。",
    ])
    s += "</svg>\n</body></html>\n"
    (OUT / "M2_retention.html").write_text(s)


# ---------------------------------------------------------------- 图 2 验证损失
def fig_val_loss():
    W, H = 1000, 620
    series = {
        "seg_box": {
            "title": "seg 框损失", "lo": 0.66, "hi": 0.98,
            "single": [0.785, 0.760, 0.738, 0.731, 0.713, 0.705, 0.694, 0.702],
            "m1": [0.936, 0.948, 0.921, 0.913, 0.887, 0.889, 0.881, 0.890],
            "b2": [0.829, 0.809, 0.804, 0.784, 0.771, 0.762, 0.756, 0.764],
            "b3": [0.685, 0.876, 0.896, 0.878, 0.861, 0.858, 0.857, 0.866],
        },
        "seg_mask": {
            "title": "seg 掩码损失", "lo": 1.34, "hi": 1.72,
            "single": [1.516, 1.489, 1.466, 1.428, 1.405, 1.375, 1.372, 1.378],
            "m1": [1.693, 1.701, 1.673, 1.649, 1.606, 1.592, 1.579, 1.584],
            "b2": [1.572, 1.554, 1.525, 1.485, 1.472, 1.449, 1.438, 1.436],
            "b3": [1.368, 1.589, 1.616, 1.592, 1.578, 1.550, 1.536, 1.546],
        },
        "pose": {
            "title": "pose 损失", "lo": 4.0, "hi": 11.2,
            "single": [7.074, 5.829, 5.225, 4.751, 4.425, 4.361, 4.307, 4.262],
            "m1": [7.272, 5.877, 5.353, 4.910, 4.662, 4.517, 4.474, 4.441],
            "b2": [7.658, 6.505, 5.865, 5.528, 5.199, 5.052, 5.010, 4.995],
            "b3": [10.803, 6.684, 5.770, 5.167, 4.919, 4.749, 4.739, 4.674],
        },
        "depth": {
            "title": "深度 dlog 损失", "lo": 0.11, "hi": 0.25,
            "single": [0.183, 0.160, 0.149, 0.138, 0.129, 0.123, 0.125, 0.123],
            "m1": [0.234, 0.219, 0.208, 0.198, 0.189, 0.186, 0.183, 0.177],
            "b2": [0.184, 0.162, 0.164, 0.147, 0.141, 0.139, 0.138, 0.138],
            "b3": [0.241, 0.227, 0.213, 0.203, 0.193, 0.186, 0.183, 0.177],
        },
    }
    layout = [("seg_box", 110, 126), ("seg_mask", 570, 126), ("pose", 110, 336), ("depth", 570, 336)]

    s = head(W, H, "M2 · 逐 epoch 验证损失：加权把 seg 与深度拉回来，担子换到了 pose",
             "留出集前 500 张（COCO + NYU），各配方 seed 0；灰细线为同配方单任务学生，灰实线为 M1 三头")
    # 图例
    lx = 110
    for lab, color, dash in (("单任务", LIGHT, None), ("M1 三头", MUTE, None),
                             ("M2b-2 任务权重", ORANGE, None), ("M2b-3 新头热身", DARK, "7 4")):
        s += line(lx, 104, lx + 22, 104, color, 2.5, dash)
        s += text(lx + 28, 108, lab, 13, INK)
        lx += 32 + len(lab) * 13 + 22

    for key, L, y0 in layout:
        d = series[key]
        lo, hi = d["lo"], d["hi"]
        px0, px1 = L, L + 320
        top, bot = y0 + 26, y0 + 158
        s += text(L, y0 + 10, d["title"], 13, INK2)
        for k in range(4):
            v = lo + (hi - lo) * k / 3
            y = bot - (v - lo) / (hi - lo) * (bot - top)
            s += line(px0, y, px1, y, FAINT, 1)
            nd = 2 if (hi - lo) <= 2 else 1
            s += text(px0 - 8, y + 4, f"{v:.{nd}f}", 10, MUTE, "end")
        for e in range(1, 9):
            x = px0 + (e - 1) / 7 * (px1 - px0)
            s += text(x, y0 + 176, str(e), 10, MUTE, "middle")
        for k, color, dash, w in (("single", LIGHT, None, 2), ("m1", MUTE, None, 2),
                                  ("b2", ORANGE, None, 2.5), ("b3", DARK, "7 4", 2)):
            pts = [(px0 + (i) / 7 * (px1 - px0), bot - (v - lo) / (hi - lo) * (bot - top)) for i, v in enumerate(d[k])]
            s += poly(pts, color, w, dash)
    s += foot([
        "纵轴各自量级，四个面板不共用刻度；每个 epoch 末在留出集前 500 张上算。",
        "b2：seg 框损失从第 1 个 epoch 起就贴着单任务走，深度贴得更近；pose 曲线明显高过另两条——加权按设计把担子换到了 pose。",
        "b3：冻结期只训头，解冻后损失跳一下再降，整条曲线与 M1 几乎重合，与保留率只动 1–1.5 个点一致。",
        "b3 的单任务对照按同样热身规则重跑（seg 框 0.694、pose 4.41、深度 dlog 0.121），与本图灰细线接近；保留率按各自对照配对计算。",
    ], y0=546, step=17)
    s += "</svg>\n</body></html>\n"
    (OUT / "M2_val_loss.html").write_text(s)


# ---------------------------------------------------------------- 图 3 同源性
def fig_lineage():
    W, H = 1000, 500
    items = [
        ("官方 s-seg ~ 官方 s-pose", 0.010, DARK),
        ("官方 s-seg ~ 官方 s-depth", 0.004, DARK),
        ("官方 s-pose ~ 官方 s-depth", 0.004, DARK),
        ("参照：s-seg ~ M1 的 seg 单任务学生", 0.980, ORANGE),
        ("参照：s-seg ~ 随机初始化", 0.023, ORANGE),
    ]
    ys = [150, 196, 242, 318, 364]
    x0, x1 = 430, 900

    s = head(W, H, "M2a · 官方 s 档三个权重不同源，官方头接不到 seg 骨干上",
             "0–22 层所有卷积核拼成一个向量后的余弦相似度；同源网络通道一一对应，相似度应接近 1")
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        gx = x0 + g * (x1 - x0)
        s += line(gx, 128, gx, 386, FAINT, 1)
        s += text(gx, 404, f"{g:.2f}", 10, MUTE, "middle")
    for i, (lab, v, color) in enumerate(items):
        y = ys[i]
        bx = x0 + (x1 - x0) * v
        s += text(x0 - 16, y + 4, lab, 13, INK, "end")
        s += f'<rect x="{x0}" y="{y-11}" width="{max(bx-x0,2):.1f}" height="22" fill="{color}" fill-opacity="0.85"/>\n'
        s += text(bx + 9, y + 4, f"{v:.3f}", 13, INK, "start", 500)
        if i == 2:
            s += text(x0 + 90, y + 4, "≈ 随机水平（0.023）", 12, MUTE)
    s += foot([
        "做法：0–22 层每个卷积核拉成向量，两个模型逐层算余弦，再把全部层拼起来算一个总值；只比卷积核，不含 BN。",
        "逐层看，官方两两在 −0.041 ~ 0.117；第 0 层只有 3 个输入通道，随机对照在该层也有 0.091，所以 s-seg ~ s-pose 的 0.117 不说明同源。",
        "拼接评测：官方 pose / depth 头接到 yolo26s-seg 的 0–22 层上，pose AP 0.0、δ1 0.511、AbsRel 0.331，与同一骨干上的随机头（0.0；0.511；0.331）没有区别。",
        "同一段拼接代码把官方头接回它自己的骨干，复现 M0 的官方值（pose 63.1、δ1 0.803），排除拼接本身出错。据此跳过 M2b-1。",
    ], y0=434, step=17)
    s += "</svg>\n</body></html>\n"
    (OUT / "M2a_lineage.html").write_text(s)


if __name__ == "__main__":
    fig_retention()
    fig_val_loss()
    fig_lineage()
    print("wrote M2_retention.html / M2_val_loss.html / M2a_lineage.html")
