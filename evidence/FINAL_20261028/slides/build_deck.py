#!/usr/bin/env python3
"""Build the academic deck: quantum-feature pose rescoring.

Run with /root/data-tmp/envs/ppt/bin/python.
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

from deck_lib import (
    AMBER, CW, EA, GREY, INK, LATIN, MATH, ML, MUTED, PANEL, PANEL_2, RULE,
    SH, SW, TEAL, TEAL_DARK, TEAL_TINT, WHITE,
    arrow, fit_report, footer, header, hline, para, rect, rich, source_note,
    table, textbox, vline,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
OUT = ROOT / "quantum_pose_rescoring_20261028.pptx"

NOTES: dict[int, str] = {}
PAGE = 0


def new_slide(prs):
    global PAGE
    PAGE += 1
    return prs.slides.add_slide(prs.slide_layouts[6])


def note(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text.strip()


# ==========================================================================
# 01 title
# ==========================================================================
def s_title(prs):
    s = new_slide(prs)
    rect(s, 0, 0, SW, 0.10, fill=TEAL)
    textbox(s, ML, 1.02, 8.0, 0.26,
            [para("论文扩展  ·  量子化学 × 分子对接", 10, TEAL, bold=True,
                  spacing=1.2)])
    textbox(s, ML, 1.34, CW, 0.80,
            [para("用量子电子密度，挑出正确的对接位姿", 37, INK, bold=True,
                  line=1.0)])
    textbox(s, ML, 2.18, CW, 0.45,
            [para("从 QM/MM 密度资源，到可部署的位姿重打分器", 18, MUTED)])
    rect(s, ML, 2.88, 1.30, 0.035, fill=TEAL)
    textbox(s, ML, 3.10, CW, 0.30,
            [para("2026-10-28  ·  交付模型 VG2QI  ·  3,899 维 LightGBM 排序器",
                  10.5, MUTED)])

    cards = [
        ("89.47%", "CASF-2016 docking power L2", "255 / 285"),
        ("69.14%", "四层隔离泛化集 E2", "280 / 405"),
        ("+7.41 pp", "量子特征的可归因增益", "E2, p = 0.0004"),
    ]
    x = ML
    for value, label, sub in cards:
        rect(s, x, 4.05, 3.72, 1.42, fill=PANEL)
        rect(s, x, 4.05, 0.045, 1.42, fill=TEAL)
        textbox(s, x + 0.28, 4.20, 3.25, 0.48,
                [para(value, 25, TEAL_DARK, bold=True, line=0.95)])
        textbox(s, x + 0.28, 4.70, 3.25, 0.24,
                [para(label, 9.6, INK, bold=True)])
        textbox(s, x + 0.28, 4.96, 3.25, 0.24,
                [para(sub, 8.6, MUTED)])
        x += 3.94

    textbox(s, ML, 5.92, CW, 0.52,
            [para("基于本组 QM/MM 电子密度资源与基准论文（目标期刊 Nature Communications）的扩展；"
                  "所有测试标签在预测锁定之后才读取。", 8.6, MUTED, line=1.25)])
    note(s, """
这份 PPT 只讲一条主线：上一篇文章已经能算出蛋白–配体界面的 QM/MM 电子密度，
本文把这份密度变成每个候选位姿的“量子指纹”，接到 Vina 的重打分上，并在一个
刻意拆掉同源/相似配体的泛化集上检验它是否真的有用。

先给结论：公开基准 CASF-2016 上 255/285（89.47%），与 GNINA 统计上不可区分；
自建四层隔离集 E2 上 280/405（69.14%），显著高于 Vina，也远高于 7 个公开 GNN，
但仍落后专用 3D 打分器 GNINA 6.67 个百分点。我们不回避这一点。

“+7.41 pp”来自 V → V+Q 的正交消融，是量子块本身带来的增益，不是换网络或调参。
""")
    footer(s, PAGE)


# ==========================================================================
# 02 what is docking
# ==========================================================================
def s_docking(prs):
    s = new_slide(prs)
    header(s, "01 · 任务", "分子对接：在蛋白口袋里，找配体最合理的摆法")

    steps = [
        ("01", "采样", "在口袋里生成大量可能的结合姿态：平移、旋转、可旋转键。"),
        ("02", "打分", "用打分函数给每个姿态一个分数，近似判断“这个姿态有多合理”。"),
        ("03", "选择", "取分数最高的姿态，作为预测的结合模式。"),
    ]
    y = 1.82
    for num, head, desc in steps:
        textbox(s, ML, y - 0.02, 0.55, 0.40,
                [para(num, 15, TEAL, bold=True)])
        textbox(s, ML + 0.62, y - 0.06, 4.95, 0.32,
                [para(head, 15, INK, bold=True)])
        textbox(s, ML + 0.62, y + 0.30, 5.05, 0.56,
                [para(desc, 10.8, MUTED, line=1.25)])
        y += 1.12

    # pocket illustration
    rect(s, 7.02, 1.82, 5.52, 3.22, fill=PANEL, radius=0.06,
         shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    textbox(s, 7.22, 1.96, 3.1, 0.24,
            [para("受体口袋（示意）", 8.6, MUTED, bold=True)])
    dots = [(7.65, 2.55), (8.15, 2.35), (8.75, 2.28), (9.35, 2.38),
            (9.95, 2.30), (10.55, 2.45), (11.10, 2.62), (11.65, 2.90),
            (8.00, 3.05), (8.65, 2.92), (9.30, 3.00), (9.95, 2.92),
            (10.60, 3.05), (11.20, 3.30), (7.85, 3.55), (8.50, 3.48),
            (9.20, 3.58), (9.95, 3.50), (10.75, 3.60), (11.45, 3.78)]
    for i, (dx, dy) in enumerate(dots):
        if i == 12:
            rect(s, dx - 0.10, dy - 0.10, 0.22, 0.22, fill=WHITE,
                 line=TEAL, shape=MSO_SHAPE.OVAL)
            rect(s, dx - 0.05, dy - 0.05, 0.11, 0.11, fill=TEAL,
                 shape=MSO_SHAPE.OVAL)
        else:
            rect(s, dx - 0.04, dy - 0.04, 0.09, 0.09, fill=GREY,
                 shape=MSO_SHAPE.OVAL)
    textbox(s, 7.22, 4.30, 5.0, 0.28,
            [para("20 个候选  →  选 1 个（E2 口径）", 10.6, INK, bold=True)])
    textbox(s, 7.22, 4.60, 5.15, 0.44,
            [para("成功判据：与晶体配体的重原子 RMSD ≤ 2 Å；CASF 用官方 decoy 全池。",
                  8.4, MUTED, line=1.18)])

    rect(s, ML, 5.62, CW, 0.74, fill=TEAL_TINT)
    rect(s, ML, 5.62, 0.05, 0.74, fill=TEAL)
    textbox(s, ML + 0.25, 5.75, CW - 0.45, 0.52,
            [rich([("本工作只做第三步的“重打分”（rescoring）：", {"bold": True}),
                   ("候选位姿已经给定，\n坐标不改，只改它们的排序。", {})],
                  size=12.5, color=INK, line=1.22)])
    note(s, """
对接不是预测“结合有多强”，而是预测“配体在口袋里长什么样”。常见流程是：
先采样出成百上千个姿态，再用打分函数排序，最后取第一名。成功与否用重原子
RMSD 衡量：把预测姿态与晶体结构逐原子比较，均方根偏差 ≤ 2 Å 就算选对。
2 Å 大约是一个化学键的尺度，也是 CASF 基准沿用多年的阈值。

真实虚拟筛选里，采样通常不是瓶颈：候选池里往往已经有近天然姿态，难的是把它
从候选池里挑出来（E2 每例 20 个；CASF 用官方 decoy 全池）。所以“重打分”是一个
独立且有意义的任务：不动坐标，只利用更多信息把排序修正。本文的所有实验都固定
候选池，只比较排序结果。
""")
    footer(s, PAGE)


# ==========================================================================
# 03 why hard
# ==========================================================================
def s_why(prs):
    s = new_slide(prs)
    header(s, "01 · 任务", "难点常常不在“生成”，而在“排序”")

    blocks = [
        ("经验打分很快，但精度有限。",
         "Vina 在公开基准 CASF-2016 上 Top-1 为 85.3%，换到四层隔离的新靶点集 E2 只有 54.6%。"),
        ("候选池里通常已经有正确答案。",
         "真正的失败不是“没生成对”，而是把正确的那一个排在了后面；排序错一位，整例就失败。"),
        ("学习型打分器在“见过类似蛋白”时很强。",
         "一旦遇到新口袋，7 个公开 GNN 在 E2 上全部低于 Vina 本身（36.8–48.9%）。"),
    ]
    y = 1.82
    for i, (lead, body) in enumerate(blocks, start=1):
        textbox(s, ML, y, 0.50, 0.38, [para(f"0{i}", 14, TEAL, bold=True)])
        textbox(s, ML + 0.60, y - 0.04, CW - 0.62, 0.34,
                [para(lead, 14.5, INK, bold=True)])
        textbox(s, ML + 0.60, y + 0.32, CW - 0.70, 0.62,
                [para(body, 11.4, MUTED, line=1.30)])
        y += 1.30

    rect(s, ML, 5.78, CW, 0.80, fill=PANEL)
    rect(s, ML, 5.78, 0.05, 0.80, fill=AMBER)
    textbox(s, ML + 0.26, 5.91, CW - 0.50, 0.56,
            [rich([("所以，一个重打分器只有在“Vina 排错”的那些候选池上工作，才有实际价值。",
                    {"bold": True})], size=12.8, color=INK)])
    note(s, """
Vina 是经验打分：氢键、疏水、碰撞、熵罚各给一个权重，速度快、可解释，但它
看不到电子极化、电荷转移、方向性弱相互作用这些细节。它在 CASF 这种“同分布”
基准上还能到 85%，一旦靶点换成训练时没见过的家族，就掉到 55% 左右。

第二点很关键：如果候选池里根本没有近天然姿态，再好的重打分器也没用。本文的
所有评测都保证池子里至少有一个 ≤ 2 Å 的姿态，问的是“你能不能把它挑出来”。
这把问题从“采样”干净地隔离成“排序”。

第三点引出本文的动机：GNN 在 CASF 上可以到 90% 以上，但在 E2 上集体掉到 50%
以下。说明它们学到的很大一部分是“这是哪个蛋白/哪个配体”的捷径，而不是可迁移
的结合物理。量子电子密度是另一类信息，可能正好补上这个缺口。
""")
    footer(s, PAGE)


# ==========================================================================
# 04 previous paper
# ==========================================================================
def s_prior(prs):
    s = new_slide(prs)
    header(s, "02 · 前作", "上一篇文章：先把 QM/MM 电子密度做成可计算的资源")

    panels = [
        (ML, "数据资源", [
            ("48,912", "个蛋白–配体几何；15,699 个 PDB 结构"),
            ("57,081", "条电子结构方法记录；干态 + 显式 TIP3P 水"),
            ("8,169", "个 ωB97X-D4/def2-TZVP 匹配重算（r2SCAN-3c 为主）"),
        ]),
        (6.74, "密度代理模型", [
            ("0.33–0.38%", "密度 NMAE（PDB 不相交测试，含 TIP3P 水）"),
            ("0.995", "口袋表面静电势 Pearson r"),
            ("0.80–1.33%", "密度梯度 NMAE，足以支撑 NCI 分析"),
        ]),
    ]
    for x, title, rows in panels:
        rect(s, x, 1.80, 5.80, 3.30, fill=PANEL)
        textbox(s, x + 0.26, 1.96, 5.2, 0.26,
                [para(title, 9.2, TEAL, bold=True)])
        yy = 2.36
        for value, label in rows:
            textbox(s, x + 0.26, yy, 2.08, 0.40,
                    [para(value, 18.5, INK, bold=True, line=0.95)])
            textbox(s, x + 2.35, yy + 0.015, 3.15, 0.62,
                    [para(label, 9.6, MUTED, line=1.18)])
            yy += 0.86

    textbox(s, ML, 5.30, CW, 0.28,
            [para("1,700 万 CPU 核时  ·  多层级标签  ·  近核/成键/弱接触/表面/低密度分区采样",
                  9.2, MUTED)])
    rect(s, ML, 5.72, CW, 0.72, fill=TEAL_TINT)
    rect(s, ML, 5.72, 0.05, 0.72, fill=TEAL)
    textbox(s, ML + 0.26, 5.84, CW - 0.50, 0.50,
            [rich([("但资源论文回答的是“密度准不准”，没有回答“密度能不能帮我们选对位姿”。",
                    {"bold": True}), ("  这正是本文要补的一环。", {})],
                  size=12.2, color=INK)])
    source_note(s, "来源：MISATO + PDBbind；资源论文目标期刊 Nature Communications。",
                y=6.62)
    note(s, """
上一篇文章是一个“资源 + 基准”工作，不是对接工作。它做了三件事：

第一，构建了一个固定协议的 QM/MM 数据集：每个复合物划出配体加近邻残基作为
QM 区，其余蛋白和水作为 MM 点电荷环境；用 r2SCAN-3c 算密度，并对子集用更高
级别的 ωB97X-D4/def2-TZVP 重算。规模是 48,912 个几何、57,081 条记录。

第二，训练了两个等变神经网络代理模型（eqDeepDFT、ChargE3Net），在 PDB 不相交
的测试集上把密度误差压到 0.33–0.38% NMAE。NMAE 是“平均绝对误差除以平均密度”，
可以理解为相对误差；0.3% 已经足以复现口袋表面的静电势（r = 0.995）。

第三，建立了密度保真度、跨层级迁移、溶剂泛化、表面静电、NCI 诊断等评测。

但它没有回答一个下游问题：这么好的密度，对“从 20 个候选位姿里选一个”有没有用？
这正是本文的起点。
""")
    footer(s, PAGE)


# ==========================================================================
# 05 pipeline
# ==========================================================================
def s_pipeline(prs):
    s = new_slide(prs)
    header(s, "03 · 方法总览", "我们的做法：把电子云变成每个位姿的“量子指纹”")

    boxes = [
        ("01", "复合物 +\n候选位姿", "1 个受体，20 个候选；\n坐标固定（E2）"),
        ("02", "QM/MM 分区\n与嵌入", "配体 + 近邻残基为 QM 区；\n其余环境为 MM 点电荷"),
        ("03", "等变 NN\n预测密度", "输出 ρ̂(r) 与 ∇ρ̂(r)；\n替代昂贵的 QM/MM 计算"),
        ("04", "量子\n描述符", "ESP 互补 + NCI 三类积分；\n27 维原始量 → 108 维"),
        ("05", "位姿\n排序器", "与 Vina、几何特征拼接；\n训练时 20 个位姿内排序"),
    ]
    x = ML
    bw, gap = 2.16, 0.22
    for num, title, desc in boxes:
        rect(s, x, 1.92, bw, 1.78, fill=PANEL)
        textbox(s, x + 0.16, 2.02, 0.6, 0.22,
                [para(num, 8.6, TEAL, bold=True)])
        textbox(s, x + 0.16, 2.28, bw - 0.30, 0.62,
                [para(title, 11.8, INK, bold=True, line=1.10)])
        textbox(s, x + 0.16, 2.94, bw - 0.28, 0.66,
                [para(desc, 9.0, MUTED, line=1.20)])
        if num != "05":
            arrow(s, x + bw + 0.035, 2.72, 0.15, 0.18, GREY)
        x += bw + gap

    textbox(s, ML, 3.92, CW, 0.28,
            [para("推理链路：NN 代理密度 → 量子描述符 → 排序；每一步都可缓存、可复用。",
                  10.2, MUTED)])

    chips = ["不改坐标", "推理时不做 QM 计算", "每例仍只选 1 个位姿"]
    x = ML
    for text in chips:
        rect(s, x, 4.55, 2.95, 0.46, fill=WHITE, line=RULE,
             shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        textbox(s, x, 4.65, 2.95, 0.28,
                [para(text, 9.6, INK, align="c")])
        x += 3.10

    rect(s, ML, 5.30, CW, 1.10, fill=TEAL_TINT)
    rect(s, ML, 5.30, 0.05, 1.10, fill=TEAL)
    textbox(s, ML + 0.26, 5.43, CW - 0.50, 0.84,
            [rich([("一句话：", {"bold": True}),
                   ("对每个候选位姿，算出它周围的电子云“长什么样、电荷怎么互补、三类非共价接触各有多强”，\n"
                    "再把这份量子指纹交给排序器，和 Vina 分、几何特征一起决定谁排第一。", {})],
                  size=11.6, color=INK, line=1.30)])
    note(s, """
整条链路可以想成“给每个候选位姿拍一张电子结构照片”：

1. 固定一个复合物和它的候选姿态（E2 20 个；CASF 官方全池），坐标不动。
2. 按固定协议划出 QM 区（配体 + 近邻残基），其余环境用 MM 点电荷表示。
3. 用训练好的等变神经网络，在界面附近的探针点上预测电子密度 ρ 和梯度。
4. 从密度算出两类量子描述符：静电势互补 E_ESP，以及 NCI 三类接触积分
   （吸引/范德华/排斥）的体积、积分和平均密度。
5. 把 108 维量子特征与 5 维 Vina 分、676 维局部几何、2,940 维残基几何、
   170 维量子×几何交互拼成 3,899 维，交给 LightGBM 在 20 个位姿内排序。

关键点：昂贵的 QM/MM 只在训练代理模型时做；推理时只跑神经网络。所以这套
特征可以进入实际筛选流程，而不是只在几篇案例上演示。
""")
    footer(s, PAGE)


# ==========================================================================
# 06 ESP
# ==========================================================================
def s_esp(prs):
    s = new_slide(prs)
    header(s, "04 · 量子特征（1/2）", "特征一：静电势互补——正负电荷是否“咬合”")

    rect(s, ML, 1.78, 6.35, 1.58, fill=PANEL)
    rect(s, ML, 1.78, 0.05, 1.58, fill=TEAL)
    textbox(s, ML + 0.28, 1.94, 5.85, 0.40,
            [para("Φ(r) = Σᵢ qᵢ / |r − rᵢ| + ∫ ρ(r′) / |r − r′| d³r′",
                  15.5, INK, font=MATH)])
    textbox(s, ML + 0.28, 2.52, 5.85, 0.40,
            [para("E_ESP = − Pearson[ Φ(lig), Φ(rec) ]  ∈ [−1, +1]",
                  15.5, TEAL_DARK, font=MATH)])
    textbox(s, ML + 0.28, 3.02, 5.85, 0.24,
            [para("Pearson = cov / (σ_lig·σ_rec)，未加权；在口袋表面同一组探针点上计算。",
                  8.2, MUTED)])

    bullets = [
        ("Φ(lig)", "配体静电势：原子电荷 + 离中心电荷位点（孤对电子、σ 空穴等）。"),
        ("Φ(rec)", "受体静电势：NN 预测密度 + MM 点电荷，在同样探针点上求和。"),
        ("负相关", "两边起伏相反 → 正负电荷互相咬合；同号区域彼此排斥。"),
        ("不是能量", "E_ESP 是无量纲相关系数，不是结合自由能，也不含熵。"),
    ]
    y = 3.56
    for head, body in bullets:
        textbox(s, ML, y, 1.15, 0.28, [para(head, 10.2, TEAL, bold=True)])
        textbox(s, ML + 1.22, y - 0.01, 5.10, 0.46,
                [para(body, 10.2, INK, line=1.18)])
        y += 0.62

    # right: complementarity chips
    textbox(s, 7.55, 1.80, 5.0, 0.26,
            [para("直观理解", 9.2, MUTED, bold=True)])
    cards = [
        ("同号电荷", "相互排斥", "互补性低", AMBER, 1.0),
        ("异号电荷", "相互吸引", "互补性高", TEAL, -1.0),
        ("极性匹配", "氢键方向对", "互补性高", TEAL, -1.0),
        ("疏水对疏水", "水被排出", "另一种匹配", MUTED, 0.0),
    ]
    yy = 2.14
    for left, right, tag, color, sign in cards:
        rect(s, 7.55, yy, 4.95, 0.78, fill=PANEL)
        rect(s, 7.70, yy + 0.18, 0.10, 0.42, fill=color)
        textbox(s, 7.96, yy + 0.14, 1.85, 0.26,
                [para(left, 10.2, INK, bold=True)])
        textbox(s, 7.96, yy + 0.43, 2.20, 0.24,
                [para(right, 8.8, MUTED)])
        textbox(s, 10.25, yy + 0.22, 2.05, 0.28,
                [para(tag, 9.2, color, bold=True, align="r")])
        yy += 0.88

    source_note(s, "ESP = 静电势；E_ESP 在 300 个表面探针点上做未加权 Pearson 相关，正值表示互补。",
                y=6.38)
    textbox(s, ML, 6.62, CW, 0.24,
            [para("注：本文的“量子”指量子化学（QM/MM 电子密度），不是量子计算。",
                  8.2, MUTED)])
    note(s, """
静电势 Φ 可以理解为“把一个单位正电荷放到 r 处，会被周围电荷推还是拉”。公式
第一项是原子电荷的库仑和，第二项是连续电子云（由 NN 密度给出）的积分。

E_ESP 的做法：在口袋表面取同一组探针点，分别算配体的 Φ 和受体的 Φ，然后求
负的 Pearson 相关系数。为什么取负？如果配体表面某处是正电势，受体对应处是负
电势，两边的起伏正好相反，相关系数为负，取负号后就是正的大值——表示“互补”。

它不是结合能：没有绝对尺度，没有范德华吸引，没有去溶剂化，也没有熵。它只回答
“电荷分布是否像拼图一样咬合”。在本文里它是 10 个量子原始描述符之一。
""")
    footer(s, PAGE)


# ==========================================================================
# 07 NCI
# ==========================================================================
def s_nci(prs):
    s = new_slide(prs)
    header(s, "04 · 量子特征（2/2）", "特征二：把非共价接触分成三类，分别“称重”")

    rect(s, ML, 1.74, CW, 0.62, fill=PANEL)
    textbox(s, ML + 0.20, 1.86, CW - 0.35, 0.36,
            [para("D = { 0.01 < w_A < 0.99 } ∩ { d_lig ≤ 4 Å } ∩ { d_pocket ≤ 4 Å } ∩ { ρ ≥ 3×10⁻⁵ a.u. }",
                  11.2, INK, font=MATH)])
    textbox(s, ML + 0.20, 2.20, CW - 0.35, 0.20,
            [para("只在“配体与口袋都足够近、且电子密度有意义”的界面支撑域内积分。",
                  8.6, MUTED)])

    forms = [
        ("X_k = ∫_D m_k · ρ² dV", "密度平方的加权积分"),
        ("V_k = ∫_D m_k dV", "有效支撑体积"),
        ("Q_k = X_k / V_k", "单位体积的平均密度"),
    ]
    x = ML
    for formula, cap in forms:
        rect(s, x, 2.58, 3.78, 0.86, fill=WHITE, line=RULE)
        textbox(s, x + 0.16, 2.68, 3.46, 0.34,
                [para(formula, 13.2, TEAL_DARK, font=MATH, align="c")])
        textbox(s, x + 0.16, 3.06, 3.46, 0.22,
                [para(cap, 8.4, MUTED, align="c")])
        x += 3.94

    rows = [
        ["区域", "典型相互作用", "物理含义", "输出"],
        [("A", {"bold": True, "color": TEAL}),
         "氢键、卤键、π–π、盐桥", "吸引区：电子密度在片段间积累", "X_A, V_A, Q_A"],
        [("W", {"bold": True, "color": TEAL}),
         "疏水接触、色散", "范德华区：密度重叠弱而宽", "X_W, V_W, Q_W"],
        [("R", {"bold": True, "color": TEAL}),
         "原子重叠、位阻", "排斥区：密度在闭壳层间被挤压", "X_R, V_R, Q_R"],
    ]
    table(s, ML, 3.68, [1.05, 3.15, 4.65, 2.92], rows, row_h=0.52,
          font=9.6, header_font=8.8,
          align=["c", "l", "l", "l"], first_col_bold=True)
    textbox(s, ML, 3.40, CW, 0.22,
            [para("10 个原始量子量 = E_ESP + 3 个区域 × (X, V, Q)", 8.6, TEAL,
                  bold=True)])

    rect(s, ML, 5.82, CW, 0.78, fill=TEAL_TINT)
    rect(s, ML, 5.82, 0.05, 0.78, fill=TEAL)
    textbox(s, ML + 0.24, 5.92, CW - 0.45, 0.60,
            [rich([("直观理解：", {"bold": True}),
                   ("不是数“有几个接触”，而是把接触处的电子云按性质分开称重——"
                    "吸引区积了多少、范德华区有多宽、排斥区有多挤。", {})],
                  size=10.8, color=INK, line=1.28)])
    source_note(s, "NCI = 非共价相互作用；积分定义参考 NCIPLOT4 (JCTC 2020)。m_k 由密度、约化梯度 s 与"
                    "sign(λ₂)ρ 构造软掩码；sign(λ₂)ρ 为 NN 代理量，不声称是真实 Hessian 特征值。", y=6.66)
    note(s, """
NCI 是 Non-Covalent Interaction（非共价相互作用）的缩写，常见于 NCIPLOT 一类
分析：用密度 ρ、约化密度梯度 s、以及 sign(λ₂)ρ 把空间分成吸引、范德华、排斥
三类区域，再在这些区域里做积分。

本文的定义很“工程化”：
- 先限定支撑域 D：离配体和口袋都 ≤ 4 Å、密度不太低、片段密度份额在 0.01–0.99
  之间（避免只属于一边的区域）。
- 再用软掩码 m_A、m_W、m_R 把三类区域分开（不是硬切，边界连续可导）。
- 对每类区域算三个量：X = ∫ m ρ² dV（密度的平方积分，强调高密度处）；
  V = ∫ m dV（区域体积）；Q = X / V（单位体积的平均密度）。
- 三个区域 × 三个量 = 9 个通道，加上 E_ESP 等，构成 10 个原始量子描述符。

软掩码的精确定义（实现里就是这么算的）：
    m0 = σ((ρc − ρ)/(f ρc)) · σ((sc − s)/(f sc))
    a  = σ((−u − τ)/(f τ)),  r = σ((u − τ)/(f τ)),  u = sign(λ2)·ρ
    mA = m0·a,  mW = m0·(1−a)·(1−r),  mR = m0·r
参数：ρc = 0.05 a.u.，sc = 0.50，τ = 0.005 a.u.，f = 0.25。
σ 是 sigmoid，所以区域边界是平滑的，不会因为一个阈值把点突然切开。

为什么用 ρ² 而不是 ρ？ρ² 对高密度区更敏感，也更接近“相互作用强度”的直觉；
同时避免低密度尾巴主导积分。直观比喻：不是数“有几个氢键”，而是把界面电子云
按“吸引/范德华/排斥”三类分别称重。
""")
    footer(s, PAGE)


# ==========================================================================
# 08 NN
# ==========================================================================
def s_nn(prs):
    s = new_slide(prs)
    header(s, "05 · 特征生成", "这些量怎么来：用等变神经网络替代昂贵的 QM/MM")

    # diagram
    rect(s, ML, 1.86, 2.55, 0.58, fill=PANEL_2)
    textbox(s, ML + 0.12, 1.97, 2.30, 0.36,
            [para("QM 原子 (Z, R)", 10.2, INK, bold=True, align="c")])
    rect(s, ML + 2.85, 1.86, 2.55, 0.58, fill=PANEL_2)
    textbox(s, ML + 2.97, 1.97, 2.30, 0.36,
            [para("MM 点电荷 (q, R)", 10.2, INK, bold=True, align="c")])

    rect(s, ML + 0.55, 2.78, 4.90, 0.62, fill=TEAL_TINT, line=TEAL)
    textbox(s, ML + 0.70, 2.91, 4.60, 0.36,
            [para("等变消息传递编码器", 11.2, TEAL_DARK, bold=True, align="c")])
    rect(s, ML + 0.55, 3.68, 4.90, 0.62, fill=TEAL_TINT, line=TEAL)
    textbox(s, ML + 0.70, 3.78, 4.60, 0.42,
            [para("探针点解码器  →  ρ̂(r)", 11.2, TEAL_DARK, bold=True, align="c")])
    rect(s, ML + 0.55, 4.58, 4.90, 0.56, fill=WHITE, line=RULE)
    textbox(s, ML + 0.70, 4.69, 4.60, 0.34,
            [para("自动微分  →  ∇ρ̂(r)", 10.6, INK, bold=True, align="c")])

    for xx in (ML + 1.80, ML + 4.10):
        arrow(s, xx, 2.47, 0.16, 0.22, GREY)
    arrow(s, ML + 2.92, 3.44, 0.16, 0.18, GREY)
    arrow(s, ML + 2.92, 4.34, 0.16, 0.18, GREY)
    textbox(s, ML, 5.30, 5.95, 0.50,
            [para("上游代理模型 eqDeepDFT：同一套原子坐标，换位姿 → 密度改变 → 描述符改变。",
                  8.8, MUTED, line=1.2)])

    # right facts
    facts = [
        ("训练输入", "QM 原子种类/坐标 + MM 点电荷"),
        ("训练标签", "r2SCAN-3c QM/MM 密度（干态 + TIP3P）"),
        ("损失函数", "NMAE = mean|ρ̂ − ρ| / mean|ρ|"),
        ("推理输出", "任意探针点的 ρ̂(r) 与 ∇ρ̂(r)"),
        ("精度", "0.33–0.38% NMAE；表面 ESP r = 0.995"),
        ("速度", "67.6 万探针点 ≈ 1.1 s / 张 RTX 6000D"),
    ]
    y = 1.86
    for label, value in facts:
        textbox(s, 7.30, y, 1.10, 0.24,
                [para(label, 8.6, TEAL, bold=True)])
        textbox(s, 8.48, y - 0.02, 4.10, 0.44,
                [para(value, 10.2, INK, line=1.16)])
        y += 0.64

    rect(s, 7.30, 5.72, 5.25, 0.62, fill=PANEL)
    textbox(s, 7.48, 5.84, 4.95, 0.40,
            [para("关键：QM/MM 只在训练时算；推理只跑 NN。", 9.2, INK, bold=True)])
    note(s, """
为什么不直接用 DFT 算每个位姿？因为太贵：一个复合物的 QM 区可能有几百个原子，
每个位姿几十万个探针点，20 个位姿就是上千万个点。资源论文记录的 QM/MM 计算量
超过 1,700 万 CPU 核时；不可能在筛选时对每个位姿现算。

代理模型的做法是“学会从环境到密度的映射”：输入是 QM 原子的种类与坐标，加上
周围 MM 点电荷的位置与电荷；输出是任意探针点上的电子密度。网络是等变的：
整体旋转/平移输入，输出会跟着同样旋转/平移，这符合物理，也让训练数据效率更高。
密度对坐标的导数由自动微分直接给出，不需要有限差分。

架构上，编码器在“QM 原子 + MM 点电荷”构成的图上做消息传递，每个原子/电荷
节点聚合邻居信息；探针点作为查询节点，与这些节点交互后解码出该点的密度。
标量通道和矢量通道一起更新，保证整体旋转/平移时输出跟着等变。

训练标签是 r2SCAN-3c 的 QM/MM 密度（部分子集有 ωB97X-D4 重算）；损失是 NMAE，
即平均绝对误差除以平均密度，所以 0.33% 可以理解为“相对误差约三千分之一”。
在 RTX 6000D 上，67.6 万个探针点约 1.1 秒；每个位姿通常 0.7–2M 个点。相比
DFT 是几个数量级的加速，这才让“每个候选位姿都算量子特征”成为可能。
""")
    footer(s, PAGE)


# ==========================================================================
# 09 ranker
# ==========================================================================
def s_ranker(prs):
    s = new_slide(prs)
    header(s, "06 · 排序模型", "排序器：3,899 维输入，输出一个位姿分数")

    rows = [
        ["块", "维数", "内容"],
        [("V", {"bold": True, "color": TEAL}), "5", "Vina 分导出：z、幅度、百分位、σ"],
        [("Q", {"bold": True, "color": TEAL}), "108", "量子：27 维 × 4 种位姿内变换"],
        [("Ge", {"bold": True, "color": TEAL}), "676", "局部原子接触几何：338 × 2"],
        [("Gr", {"bold": True, "color": TEAL}), "2,940", "残基级接触谱：1,470 × 2"],
        [("Q×G", {"bold": True, "color": TEAL}), "170", "量子 × 几何交互：裁剪乘积"],
        [("合计", {"bold": True}), "3,899", "每个候选位姿一行"],
    ]
    table(s, ML, 1.80, [0.95, 0.95, 4.42], rows, row_h=0.50,
          font=9.8, header_font=8.8, align=["c", "c", "l"])

    rect(s, 7.30, 1.80, 5.22, 1.00, fill=PANEL)
    rect(s, 7.30, 1.80, 0.05, 1.00, fill=TEAL)
    textbox(s, 7.54, 1.93, 4.78, 0.34,
            [para("score(x) = trees(x) − z(Vina)", 15.0, TEAL_DARK,
                  font=MATH)])
    textbox(s, 7.54, 2.33, 4.78, 0.30,
            [para("输入 20×3,899；输出 20 个分数。", 8.8, MUTED)])

    textbox(s, 7.30, 3.02, 5.20, 1.30,
            [para("训练时每个复合物的 20 个候选为一个查询组，做 listwise 排序；"
                   "标签是 RMSD ≤ 2 Å 的二值相关性；最后组内取 argmax。",
                  10.0, INK, line=1.30)])
    facts = [
        "LightGBM lambdarank · 1000 棵树 · 3 个 seed 平均",
        "训练 6,795 例 × 20 位姿 = 135,900 行",
        "超参只在纯几何臂上搜索一次，量子臂完全继承",
    ]
    y = 4.30
    for fact in facts:
        textbox(s, 7.30, y, 5.18, 0.42,
                [para(fact, 9.4, MUTED, line=1.18, bullet=True)])
        y += 0.47

    rect(s, ML, 5.98, CW, 0.70, fill=TEAL_TINT)
    rect(s, ML, 5.98, 0.05, 0.70, fill=TEAL)
    textbox(s, ML + 0.24, 6.08, CW - 0.45, 0.52,
            [rich([("为什么不用大网络：", {"bold": True}),
                   ("监督只有 6,795 个排序任务；特征量纲差异大；消融要求“只换信息、不换学习器”；"
                    "树模型（GBDT）逐字节可复现。", {})], size=9.8, color=INK, line=1.25)])
    note(s, """
输入不是一张图，而是每个位姿的 3,899 个标量，分成五块：

V（5 维）：Vina 分的各种变换，包括 z 分数、幅度、百分位秩和位姿间的标准差。
Q（108 维）：10 个原始量子描述符（E_ESP、X/V/Q 三组）先做 arcsinh 压缩和候选内
标准化，得到 27 维；再分别用原值、相对“Vina 最优位姿”的增量、位姿均值和位姿
极差四种变换展开，得到 108 维。
Ge（676 维）：配体原子与受体原子的局部接触直方图、最近距离分位数、接触占比、
原子重叠势、惯性特征等；原值 + 相对最优位姿的增量。
Gr（2,940 维）：按“残基 × 受体原子类 × 配体元素”统计的接触谱，两种距离势
（r⁻⁶、r⁻¹），原值 + 裁剪 z 分数。
Q×G（170 维）：量子通道与局部接触统计的乘积，显式给模型“条件交互”的假设。

输出：LightGBM 的 lambdarank 在 20 个候选内做 listwise 排序；训练时
init_score = −z(Vina)，所以模型输出等于“Vina 排序的负 z 分 + 树的修正”。
输入张量的形状是“每例 20 × 3,899”，输出是每例 20 个分数，取 argmax 即所选位姿。
label 是 RMSD ≤ 2 Å 的二值标签，和 Top-1 的定义完全一致。

这里的 6,795 例是交付模型 VG2QI 的冻结训练成员；数据池之后继续增长，但模型成员不变。

为什么是 GBDT 而不是 MLP？有效监督只有 6,795 个查询组，MLP 参数远超样本；
特征量纲从 kcal/mol 到 arcsinh 密度差异极大，树只依赖序关系；Δ-learning 的
先验是加性的，树集成天然适配；而且 11 个消融臂必须共用同一个学习器，才能把
差异归因给特征；最后，deterministic 模式让模型文件可逐字节复现。
""")
    footer(s, PAGE)


# ==========================================================================
# 10 metric
# ==========================================================================
def s_metric(prs):
    s = new_slide(prs)
    header(s, "07 · 指标", "只看一件事：Top-1 位姿选对了没有")

    textbox(s, ML, 1.80, 6.05, 1.18,
            [para("对每例的候选位姿打分，取分数最高的一个。\n"
                   "若它与晶体配体的重原子 RMSD（均方根偏差）≤ 2.0\u00A0Å，记为成功。"
                   "E2 每例固定 20 个候选；CASF 用官方 decoy 全池。",
                  11.0, INK, line=1.28)])
    rect(s, ML, 3.02, 6.05, 0.72, fill=PANEL)
    textbox(s, ML + 0.20, 3.16, 5.65, 0.42,
            [para("Top-1 = (1/N) · Σᵢ 1[ RMSD(poseᵢ*) ≤ 2.0 Å ]",
                  13.0, TEAL_DARK, font=MATH, align="c")])

    notes = [
        ("2 Å 是什么", "约一个化学键的尺度；晶体结构本身有实验误差；CASF 沿用此阈值。"),
        ("宏平均", "先按受体簇算成功率再平均，避免大簇主导总体数字。"),
        ("置信区间", "按受体簇做配对 bootstrap，20,000 次；p 值回答“差异是否只是抽样波动”。"),
    ]
    y = 4.02
    for head, body in notes:
        textbox(s, ML, y, 1.30, 0.26, [para(head, 10.0, TEAL, bold=True)])
        textbox(s, ML + 1.38, y - 0.01, 4.65, 0.42,
                [para(body, 9.6, INK, line=1.18)])
        y += 0.58

    # ruler
    textbox(s, 7.35, 1.80, 5.2, 0.26,
            [para("一例的 20 个候选位姿（E2 示意）", 9.0, MUTED, bold=True)])
    x0, scale = 7.55, 0.80
    rect(s, x0, 2.55, 2 * scale, 0.95, fill=TEAL_TINT)
    hline(s, x0, 3.02, 6 * scale, INK, 1.0)
    for rmsd in range(0, 7):
        xx = x0 + rmsd * scale
        vline(s, xx, 2.97, 0.10, INK, 1.0)
        textbox(s, xx - 0.14, 3.14, 0.30, 0.22,
                [para(str(rmsd), 8.0, MUTED, align="c")])
    textbox(s, x0 + 2 * scale + 0.10, 2.62, 1.8, 0.24,
            [para("成功区 ≤ 2 Å", 8.6, TEAL, bold=True)])
    for rmsd, success in [(0.4, True), (0.9, True), (1.35, True), (1.7, True),
                          (2.4, False), (3.1, False), (4.2, False), (5.1, False)]:
        xx = x0 + rmsd * scale
        fill = TEAL if success else GREY
        rect(s, xx - 0.055, 2.965, 0.11, 0.11, fill=fill,
             shape=MSO_SHAPE.OVAL)
    textbox(s, x0, 3.52, 5.0, 0.24,
            [para("RMSD（Å）", 8.4, MUTED)])
    textbox(s, 7.35, 3.98, 5.15, 1.55,
            [para("只有被选中的第一名计入成功或失败；第 2 名及以后怎么排，不影响这一例的分数。",
                  9.8, MUTED, line=1.30),
             para("所以模型只需要“把对的顶上来”，不需要把每个位姿的 RMSD 都预测准。",
                  9.8, MUTED, line=1.30, space_before=6)])

    rect(s, ML, 6.05, CW, 0.60, fill=PANEL)
    textbox(s, ML + 0.24, 6.16, CW - 0.45, 0.40,
            [para("不报亲和力相关系数：本任务只问“选哪个姿态”，不问“结合多强”。",
                  10.2, INK, bold=True)])
    note(s, """
Top-1 成功率 = 每个复合物只允许选一个位姿，选对了就 1，选错就 0，最后取平均。
“选对”的定义是：所选位姿与晶体配体的重原子 RMSD ≤ 2 Å。重原子指非氢原子；
RMSD 是逐原子距离的均方根，不做叠合（in place），因为对接本来就在同一个坐标系里。

为什么是 2 Å？这是 CASF 基准的惯例，大约相当于一个化学键的长度。晶体结构本身
有实验误差（约 0.2–0.5 Å），配体也有柔性；2 Å 是一个“拓扑上基本正确”的宽松阈值。
更严格的 1 Å 会让所有方法都很难看，更宽松的 3 Å 又会把明显错位的姿态算对。

宏平均：CASF 有 58 个蛋白组分簇，E2 有 358 个 40% 受体簇。如果某个簇有很多案例，
直接算总体成功率会被它主导；所以先在每个簇内算成功率，再对簇等权平均。本文所有
表格同时给合并成功率和宏平均，二者相差不超过 1.1 个百分点。

置信区间和 p 值：同一个蛋白的多个案例并不独立，所以按“簇”重采样（cluster
bootstrap），而不是按案例重采样。配对比较时，对每个簇同时取两个方法的差值，
重复 20,000 次，得到差值的分布；p 值回答“如果两个方法其实一样，看到这么大差异
的概率有多大”。本文所有 p 值都来自这个流程，不是简单的 t 检验。
""")
    footer(s, PAGE)


# ==========================================================================
# 11 E2
# ==========================================================================
def s_e2(prs):
    s = new_slide(prs)
    header(s, "08 · 泛化集", "自建 E2：四层隔离，专门拆掉“记忆捷径”")

    # funnel
    textbox(s, ML, 1.78, 4.5, 0.24,
            [para("从候选到可评测", 9.0, MUTED, bold=True)])
    stages = [("947", "已对接、已制备的候选", 4.30),
              ("729", "受体去同源（40% 簇）", 3.45),
              ("649", "配体骨架去重（Murcko）", 3.05),
              ("605", "配体去类似物（ECFP4 < 0.40）", 2.85),
              ("405", "G1/G2 门控后可评测", 2.45)]
    y = 2.12
    for value, label, width in stages:
        rect(s, ML, y, width, 0.46, fill=TEAL if value == "405" else PANEL_2)
        textbox(s, ML + 0.14, y + 0.10, 0.85, 0.26,
                [para(value, 10.6, WHITE if value == "405" else INK, bold=True)])
        textbox(s, ML + 1.02, y + 0.12, 3.3, 0.24,
                [para(label, 8.4, WHITE if value == "405" else MUTED)])
        y += 0.56
    textbox(s, ML, 4.98, 4.55, 0.55,
            [para("405 例 = 358 个 40% 受体簇；其中 314 例从未在任何历史分析中曝光。",
                  8.8, INK, line=1.25)])

    rows = [
        ["层", "隔离什么", "判据", "参考"],
        [("L1", {"bold": True, "color": TEAL}), "语料", "不在 PDBbind general / CASF", "CASF-2016; PDBbind"],
        [("L2", {"bold": True, "color": TEAL}), "受体", "与 8,102 例开发池无共享 40% 序列簇", "MMseqs2 (2017)"],
        [("L3", {"bold": True, "color": TEAL}), "骨架", "与 3,570 个开发骨架全不同", "Bemis & Murcko (1996)"],
        [("L4", {"bold": True, "color": TEAL}), "类似物", "对 8,102 个开发配体 Tanimoto < 0.40", "Rogers & Hahn (2010)"],
        [("G1/G2", {"bold": True, "color": TEAL}), "可用性", "20/20 位姿有量子描述符；\n至少 1 个位姿 ≤ 2 Å", "本文协议"],
    ]
    table(s, 5.55, 1.80, [0.78, 1.00, 3.55, 1.68], rows, row_h=0.62,
          font=8.8, header_font=8.4, align=["c", "l", "l", "l"])

    rect(s, ML, 5.72, CW, 0.72, fill=TEAL_TINT)
    rect(s, ML, 5.72, 0.05, 0.72, fill=TEAL)
    textbox(s, ML + 0.26, 5.84, CW - 0.50, 0.50,
            [rich([("目标：", {"bold": True}),
                   ("让模型无法靠“这是哪个蛋白、哪个配体”得分，只能靠“这个姿态本身好不好”。"
                    "成员资格只看化学与身份，从不读取任何模型分数。", {})],
                  size=10.6, color=INK, line=1.24)])
    source_note(s, "设计参考：MoleculeNet 的 scaffold split（2018）；PoseBusters 的物理有效性检查（2024）。"
                    "多样性：365 个 Murcko 骨架（90% 唯一），最大受体簇仅 3 例。", y=6.58)
    note(s, """
E2 的核心不是“再找一个测试集”，而是“把训练时可能被记住的线索全部拆掉”。四层
分别对应四种泄漏：

L1 语料：案例不能来自 PDBbind general 或 CASF，避免“同一个复合物换个名字”。
L2 受体：与 8,102 例开发池的受体序列做 40% 一致性聚类，不能共享任何簇。40% 比
常见的 30% 家族阈值更细，目的是把“近同源”也排除掉。
L3 骨架：配体的 Bemis–Murcko 骨架必须与 3,570 个开发骨架全不同。骨架是分子的
“环系 + 连接方式”，相同骨架通常意味着相似的结合模式。
L4 类似物：用 ECFP4 指纹算 Tanimoto，与开发池任何配体都必须 < 0.40。ECFP4 是
最常用的圆形指纹；0.40 是一个保守的“非类似物”阈值。

通过四层后剩 605 例。再做两个与模型无关的门控：G1 要求 20 个位姿都有已发布、
有限、非退化的量子描述符（不允许整例回退 Vina）；G2 要求池里至少有一个 ≤ 2 Å
的位姿（否则 Top-1 没定义）。最后 405 例，358 个受体簇。

405 例里 91 例在历史分析中被看过（模型结果被人工查看），314 例从未曝光。主表
用 405，稳健性用 314；两者结论一致。

多样性：365 个不同 Murcko 骨架（90% 唯一），最大受体簇只有 3 例（0.74%），
Kish 有效簇数 312.8，含卤素配体 39%。不是“同一个家族堆出来的测试集”。
""")
    footer(s, PAGE)


# ==========================================================================
# 12 results
# ==========================================================================
def s_results(prs):
    s = new_slide(prs)
    header(s, "09 · 结果", "结果：公开基准并列第一梯队，分布外明显优于 GNN")

    cards = [
        ("89.47%", "CASF-2016 L2", "255 / 285；与 GNINA 无显著差异（p = 0.86）"),
        ("69.14%", "E2 四层隔离", "280 / 405；比 Vina 高 14.57 pp（p < 1e-4）"),
        ("68.15%", "E2 从未曝光", "214 / 314；结论不依赖已看过的 91 例"),
    ]
    x = ML
    for value, label, sub in cards:
        rect(s, x, 1.72, 3.74, 1.08, fill=PANEL)
        textbox(s, x + 0.18, 1.82, 3.38, 0.40,
                [para(value, 19.5, TEAL_DARK, bold=True)])
        textbox(s, x + 0.18, 2.24, 3.38, 0.22,
                [para(label, 8.9, INK, bold=True)])
        textbox(s, x + 0.18, 2.46, 3.38, 0.26,
                [para(sub, 7.7, MUTED)])
        x += 3.97

    s.shapes.add_picture(str(ASSETS / "fig_benchmarks.png"), Inches(ML),
                         Inches(2.98), width=Inches(7.55))
    textbox(s, 8.55, 3.05, 4.0, 3.20,
            [para("对 7 个公开 GNN", 9.0, TEAL, bold=True),
             para("+20.2 ~ +32.4 pp，全部显著（p < 1e-4）。", 10.6, INK,
                  line=1.18, space_after=10),
             para("对 Vina", 9.0, TEAL, bold=True),
             para("+14.57 pp（全量）；+15.92 pp（未曝光子集）。", 10.6, INK,
                  line=1.18, space_after=10),
             para("对 GNINA", 9.0, AMBER, bold=True),
             para("−6.67 pp（p = 0.009）。如实报告，不主张超过专用的三维打分器。",
                  10.4, INK, line=1.18)])
    source_note(s, "配对 cluster bootstrap，20,000 次；CASF 以 58 个蛋白组分为单元，E2 以 358 个受体簇为单元。",
                y=6.60)
    note(s, """
左图 CASF-2016：本文 89.47%，GNINA 90.18%，GenScore 集成 91.23%，RTMScore 集成
89.82%。与 GNINA、GenScore、RTMScore 的差异都不显著（p = 0.86 / 0.43 / 1.00），
可以理解为“同一梯队”。同时显著高于 Vina（85.26%）和 PIGNet2（72.98%）。

右图 E2：本文 69.14%，GNINA 75.80%，Vina 54.57%，7 个公开 GNN 在 36.79–48.89%
之间。注意：所有 GNN 都低于 Vina 本身。本文比最好的 GNN（RTMScore 集成 48.89%）
高 20.25 pp，比最弱的 PIGNet2 单体（36.79%）高 32.35 pp。

对 GNINA 我们落后 6.67 pp（p = 0.009），未曝光子集落后 6.05 pp（p = 0.048）。
这是一个真实差距，原因是 GNINA 用三维体素 CNN 直接看形状与电子密度类特征，
信息源更强。本文的定位不是“超越最强专用打分器”，而是“用可解释的量子标量特征，
在分布外把重打分从不可用拉到可用”。

为什么 CASF 和 E2 的名次会反转？CASF 的候选池是同分布的、Vina 已经很强（85%），
留给重打分器的空间小；E2 是四层隔离的新靶点，Vina 掉到 55%，重打分器的价值
才显现。这个对比本身就是论文的一个结论。
""")
    footer(s, PAGE)


# ==========================================================================
# 13 baselines
# ==========================================================================
def s_baselines(prs):
    s = new_slide(prs)
    header(s, "10 · 对比模型", "对比的都是谁：三类打分器，五个学习型模型 + Vina")

    rows = [
        ["方法", "类型", "期刊（年）", "E2", "CASF"],
        [("本文 VG2QI", {"bold": True, "color": TEAL}), "量子特征 + GBDT 重打分",
         "本工作（2026）", ("69.14", {"bold": True}), ("89.47", {"bold": True})],
        ["GNINA 1.3", "三维 CNN", "J. Cheminform. (2025)", "75.80", "90.18"],
        ["GenScore（集成）", "图神经网络", "Chem. Sci. (2023)", "48.64", "91.23"],
        ["RTMScore（集成）", "图神经网络", "J. Med. Chem. (2022)", "48.89", "89.82"],
        ["PIGNet", "物理先验 GNN", "Chem. Sci. (2022)", "42.96", "87.72"],
        ["PIGNet2（集成）", "物理先验 GNN", "Digital Discovery (2024)", "44.44", "77.19"],
        ["AutoDock Vina", "经验打分", "J. Comput. Chem. (2010)", "54.57", "85.26"],
    ]
    table(s, ML, 1.80, [2.20, 2.55, 3.35, 1.75, 1.85], rows, row_h=0.40,
          font=9.4, header_font=8.9,
          align=["l", "l", "l", "c", "c"], first_col_bold=False, zebra=False)

    textbox(s, ML, 5.08, CW, 0.48,
            [para("覆盖：GNINA 405/405；GenScore、RTMScore 400/405；PIGNet 系列 364/405（缺失来自官方口袋提取失败）。"
                   "表中为各模型代表配置；7 个 GNN = 四个模型的单体与集成。",
                  7.9, MUTED, line=1.18)])

    rect(s, ML, 5.66, CW, 0.78, fill=TEAL_TINT)
    rect(s, ML, 5.66, 0.05, 0.78, fill=TEAL)
    textbox(s, ML + 0.26, 5.78, CW - 0.50, 0.54,
            [rich([("读表要点：", {"bold": True}),
                   ("同一个模型，CASF 与 E2 的名次可以完全反转——GenScore 从 91.23% 掉到 48.64%，"
                    "而 GNINA 只掉 14.4 pp。这就是“分布外”的含义。", {})],
                  size=10.2, color=INK, line=1.26)])
    note(s, """
三类方法：

1. 经验打分：AutoDock Vina。氢键、疏水、碰撞、熵罚的加权和，速度极快，是绝大多数
   虚拟筛选的默认基线。它不知道电子结构，但在同分布数据上很稳。

2. 图神经网络（GNN）：GenScore、RTMScore、PIGNet、PIGNet2。它们把蛋白–配体
   复合物表示成图，用消息传递学局部化学环境，再回归亲和力或姿态分数。GenScore
   和 RTMScore 用残基–原子距离似然 + 图 Transformer；PIGNet 系列加入物理先验
   （距离依赖的相互作用项）。它们在同分布的 CASF 上非常强（87–91%）。

3. 三维卷积：GNINA 1.3。把口袋体素化，用 3D CNN 同时学形状与打分，是当前最强的
   专用打分器之一。它在 E2 上仍有 75.80%，掉幅最小。

表里的期刊和年份：
- GNINA 1.3, J. Cheminform. 2025
- GenScore, Chem. Sci. 2023（RTMScore 的扩展，强调 scoring/docking/ranking/screening 平衡）
- RTMScore, J. Med. Chem. 2022
- PIGNet, Chem. Sci. 2022
- PIGNet2, Digital Discovery 2024
- AutoDock Vina, J. Comput. Chem. 2010

所有基线都用官方权重，在同一批候选位姿上重新打分；不是抄论文里的数字。覆盖率
不同是因为部分案例的官方口袋提取失败，配对检验只在共同案例上做，避免“用缺失
案例拉低对手”。
""")
    footer(s, PAGE)


# ==========================================================================
# 14 why GNN weak
# ==========================================================================
def s_why_gnn(prs):
    s = new_slide(prs)
    header(s, "10 · 对比模型", "为什么 GNN 在分布外会失手")

    s.shapes.add_picture(str(ASSETS / "fig_drop.png"), Inches(ML),
                         Inches(1.82), width=Inches(7.05))
    textbox(s, 8.10, 1.82, 4.45, 0.26,
            [para("三个原因", 9.2, TEAL, bold=True)])
    blocks = [
        ("记住“谁”，而不是“怎么结合”。",
         "训练集里同一蛋白家族、相似配体反复出现；网络可以靠身份特征得分。E2 已把同源受体、相似骨架、相似配体全部移除。"),
        ("只看局部，看不到全局。",
         "消息传递的感受野有限；位姿好坏取决于整体形状互补、长程静电与去溶剂化，这些不是局部化学环境能决定的。"),
        ("训练目标错位。",
         "多数模型学的是“晶体复合物的亲和力”，不是“20 个诱饵里选一个”；诱饵分布与训练负例不同。"),
    ]
    y = 2.18
    for i, (head, body) in enumerate(blocks, start=1):
        textbox(s, 8.10, y, 0.28, 0.24, [para(f"{i}", 10.0, TEAL, bold=True)])
        textbox(s, 8.42, y - 0.02, 4.10, 0.30,
                [para(head, 9.8, INK, bold=True)])
        textbox(s, 8.42, y + 0.26, 4.10, 0.72,
                [para(body, 8.8, MUTED, line=1.20)])
        y += 1.02

    rect(s, ML, 5.42, CW, 0.86, fill=PANEL)
    rect(s, ML, 5.42, 0.05, 0.86, fill=AMBER)
    textbox(s, ML + 0.26, 5.54, CW - 0.50, 0.64,
            [rich([("证据：", {"bold": True}),
                   ("7 个 GNN 从 CASF 到 E2 掉了 33–45 pp，全部低于 Vina；GNINA 只掉 14 pp。"
                    "说明缺的是可迁移的物理信息，而不是网络容量。", {})],
                  size=10.4, color=INK, line=1.26)])
    source_note(s, "相关证据：PoseBusters, Chem. Sci. 2024（对新颖序列泛化失败）；"
                    "NextTopDocker, J. Med. Chem. 2026（端到端 ML 对接的局限与混合重打分的优势）；"
                    "Shen et al., WIREs Comput. Mol. Sci. 2020。", y=6.40)
    note(s, """
这张“哑铃图”把同一模型在两个测试集上的成绩连起来：空心圆是 CASF，实心圆是 E2，
连线越长，掉得越狠。

- GNINA：90.18 → 75.80，掉 14.4 pp，最稳。
- 本文：89.47 → 69.14，掉 20.3 pp。
- Vina：85.26 → 54.57，掉 30.7 pp。
- GenScore：91.23 → 48.64，掉 42.6 pp。
- RTMScore：89.82 → 48.89，掉 40.9 pp。
- PIGNet：87.72 → 42.96，掉 44.8 pp。
- PIGNet2：77.19 → 44.44，掉 32.8 pp。

为什么 GNN 掉得最狠？三个机制：

第一，捷径学习。PDBbind 里同一蛋白家族、同一配体系列大量出现；随机或骨架划分
仍会留下“近亲”。网络只要认出“这是哪个口袋”，就能在训练/测试同分布时得分，不必
学真正的物理。E2 把受体同源、骨架相同、配体相似全部排除，捷径失效。

第二，局部性与全局性。GNN 的消息传递通常几层，感受野是局部的；但位姿好坏取决于
整体形状互补、长程静电、去溶剂化。这些是“全局”量，局部化学环境无法决定。

第三，目标错位。多数打分器训练的是“晶体复合物的亲和力回归”，不是“20 个诱饵里
选一个”。它们的负例分布与真实候选池不同；在 CASF 的官方 decoy 上还能用，换到
新的候选池就失效。

一个重要限定：这不是说 GNN 没用。它们在 CASF 上确实很强（GenScore 91.23%），
问题在于“分布外”。这也解释了为什么 GNINA 这种保留三维形状/静电信息的模型
掉得最少——物理信息比“身份记忆”更可迁移。
""")
    footer(s, PAGE)


# ==========================================================================
# 15 ablation
# ==========================================================================
def s_ablation(prs):
    s = new_slide(prs)
    header(s, "11 · 消融", "关键证据：增益来自量子信息，不是多了 108 列")

    s.shapes.add_picture(str(ASSETS / "fig_ablation.png"), Inches(ML),
                         Inches(2.02), width=Inches(6.95))
    textbox(s, ML, 5.04, 6.95, 0.24,
            [para("E2（405 例）Top-1 成功率；同一学习器、同一超参、同一划分。",
                  8.2, MUTED)])

    items = [
        ("只加量子", "V → V+Q", "+7.41 pp", "p = 0.0004"),
        ("几何之上再加", "VG2 → VG2Q", "+3.70 pp", "p = 0.017"),
        ("同容量对照", "shuffle / zero", "+2.96 / +3.70 pp", "p = 0.050 / 0.017"),
    ]
    y = 1.82
    for label, comp, delta, p in items:
        rect(s, 7.95, y, 4.60, 0.78, fill=PANEL)
        textbox(s, 8.10, y + 0.10, 2.10, 0.24,
                [para(label, 8.6, TEAL, bold=True)])
        textbox(s, 8.10, y + 0.36, 2.20, 0.26,
                [para(comp, 9.2, MUTED, font=MATH)])
        textbox(s, 10.20, y + 0.12, 2.20, 0.30,
                [para(delta, 13.0, INK, bold=True, align="r")])
        textbox(s, 10.20, y + 0.45, 2.20, 0.22,
                [para(p, 7.8, MUTED, align="r")])
        y += 0.88

    textbox(s, 7.95, 4.52, 4.60, 0.66,
            [rich([("量子块占 2.9% 的列，却贡献 15.2% 的增益；", {"bold": True}),
                   ("打乱后回到 3.2%，即随机水平。", {})], size=9.6, color=INK,
                  line=1.24)])
    textbox(s, 7.95, 5.10, 4.60, 0.24,
            [para("开发集 5 次独立重划分：5/5 同向。", 8.6, MUTED)])

    rect(s, ML, 5.48, CW, 1.02, fill=TEAL_TINT)
    rect(s, ML, 5.48, 0.05, 1.02, fill=TEAL)
    textbox(s, ML + 0.26, 5.60, CW - 0.50, 0.80,
            [rich([("shuffle / zero 是什么：", {"bold": True}),
                   ("保持列数、分布与树的容量不变，只把量子块在 20 个位姿间随机置换（shuffle）"
                    "或置零（zero）。\n"
                    "若增益只是“多了几列”，这两个对照应至少持平；实测却低 2.96 / 3.70 pp。", {})],
                  size=9.8, color=INK, line=1.26)])
    note(s, """
消融的逻辑是“只换信息、不换学习器”：所有臂都是同一个 LightGBM、同一套超参
（超参只在纯几何臂 VG2 上搜索一次，然后全部继承）、同一训练/验证划分、同一
预测锁。所以臂间差异只能来自输入特征。

三组正交对比回答三个不同问题：

1. 只加量子有没有用？V（5 维 Vina）57.78% → V+Q 65.19%，+7.41 pp，p = 0.0004。
2. 已经有几何了，再加量子还有没有边际增益？VG2（全几何）66.42% → VG2Q 70.12%，
   +3.70 pp，p = 0.017；在残基几何上 VR → VRQ 是 +3.46 pp，p = 0.020。
3. 增益是来自信息还是容量？这是最关键的设计：shuffle 和 zero 保持列数、各列
   分布、树的分裂自由度完全不变，只破坏“位姿↔量子”的对应关系。VG2Q 70.12%，
   shuffle 67.16%（低 2.96 pp，p = 0.050），zero 66.42%（低 3.70 pp，p = 0.017）。
   如果增益只是“多了 108 列让树多几个分裂点”，这两个对照应该持平甚至更高；
   实测的落差说明增益来自量子信息本身。

增益占比：在 VG2Q 里量子块只占 108/3,729 = 2.9% 的列，却贡献 15.2% 的输出方差
增益；把对应关系打乱后掉到 3.2%，正好是随机水平。交付模型 VG2QI 加上 170 维
交互项后，量子直接 + 交互合计 18.7%。

稳定性：在开发集上做五次独立重划分，VG2Q−VG2 五次差值 1.60/3.58/2.70/2.53/1.61
pp，均值 +2.40，5/5 同向；VG2Q−shuffle 均值 +2.30，5/5 同向。不是某一次划分的
偶然。
""")
    footer(s, PAGE)


# ==========================================================================
# 16 mechanism + conclusion
# ==========================================================================
def s_conclusion(prs):
    s = new_slide(prs)
    header(s, "12 · 机制与结论", "量子特征补的，正是 Vina 漏掉的那部分信息")

    textbox(s, ML, 1.80, 6.05, 0.26,
            [para("机制证据", 9.2, TEAL, bold=True)])
    left = [
        ("分层。", "Vina 排错的 171 例上，量子块带来 +6.43 pp（p = 0.035）；\n"
                  "Vina 已排对的 234 例上只有 +0.43 pp（p = 1.00）。"),
        ("正交。", "量子块与几何块的预测秩 median |Spearman| = 0.323，不是几何的线性复述。"),
        ("单描述符。", "最强量子描述符 X_W@2 的 AUC = 0.752，高于 Vina 分（0.743）"
                     "和最强几何描述符（0.615）。"),
    ]
    y = 2.16
    for head, body in left:
        textbox(s, ML, y, 0.90, 0.26, [para(head, 9.8, INK, bold=True)])
        textbox(s, ML + 0.95, y - 0.01, 5.05, 0.92,
                [para(body, 9.5, MUTED, line=1.24)])
        y += 1.02

    rect(s, ML, 5.32, 6.05, 0.72, fill=TEAL_TINT)
    textbox(s, ML + 0.18, 5.43, 5.72, 0.54,
            [para("量子特征不是几何的替代品，而是补上 Vina 在极性/接触判断上的盲区。",
                  9.8, INK, bold=True, line=1.22)])

    textbox(s, 7.10, 1.80, 5.30, 0.26,
            [para("三条结论", 9.2, TEAL, bold=True)])
    conclusions = [
        "在四层隔离集上，量子特征提供 +7.41 pp 增益；容量对照 +2.96~3.70 pp。",
        "显著优于 Vina（+14.57 pp）与全部 7 个公开 GNN（+20.2 ~ +32.4 pp）。",
        "公开基准与 GNINA 等价（p = 0.86）；分布外仍落后 6.67 pp（p = 0.009）。",
    ]
    y = 2.14
    for i, text in enumerate(conclusions, start=1):
        textbox(s, 7.10, y, 0.30, 0.24, [para(f"{i}", 9.0, TEAL, bold=True)])
        textbox(s, 7.42, y - 0.02, 4.95, 0.66,
                [para(text, 9.0, INK, line=1.22)])
        y += 0.72

    textbox(s, 7.10, 4.34, 5.30, 0.24,
            [para("边界（必须一起读）", 9.2, AMBER, bold=True)])
    limits = [
        "尚未超过专用 3D 打分器 GNINA。",
        "405 例以中性闭壳层配体为主（带电 2/405），不覆盖永久带电药物。",
        "91/405 例曾在历史分析中曝光；314 例未曝光子集结论一致。",
        "不预测结合自由能；只做位姿排序。",
    ]
    y = 4.66
    for text in limits:
        textbox(s, 7.10, y, 5.25, 0.42,
                [para(text, 8.6, MUTED, line=1.16, bullet=True)])
        y += 0.44

    rect(s, ML, 6.28, CW, 0.50, fill=PANEL)
    textbox(s, ML + 0.20, 6.38, CW - 0.40, 0.32,
            [para("一句话：量子特征把重打分从“更差”拉回“可用”，并在 Vina 失效的地方提供增益。",
                  10.2, INK, bold=True)])
    note(s, """
机制证据有三条，互相独立：

1. 分层分析：把 E2 按“Vina 自己有没有选对”分成两层。分层只用 Vina 的 Top-1 和
   标签，不含任何本文模型的输出，所以不可能被调参迎合。在 Vina 排错的 171 例上，
   量子块（VG2Q − shuffle）带来 +6.43 pp（p = 0.035）；在 Vina 已排对的 234 例上
   只有 +0.43 pp（p = 1.00）。也就是说，量子特征几乎只在 Vina 失效的地方起作用，
   在 Vina 已经对的地方不添乱。

2. 秩正交性：量子块与几何块的预测秩，median |Spearman| = 0.323。两者给出的排序
   大部分不同，量子块不是几何的线性重述。

3. 单描述符判别力：最强量子描述符 X_W@2 的 AUC = 0.752，略高于 Vina 分 0.743，
   远高于最强局部几何描述符 0.615。注意这是“单个标量”的判别力，不是模型整体。

结论三条：量子增益可归因、对 Vina 和 GNN 显著领先、公开基准与 GNINA 等价。

边界四条：没有超过 GNINA；配体以中性闭壳层为主；91 例曾曝光；只做位姿排序，
不做亲和力预测。把这些写在 PPT 上，是为了让听众知道我们主张的边界在哪里。
""")
    footer(s, PAGE)


# ==========================================================================
# 17 references
# ==========================================================================
def s_refs(prs):
    s = new_slide(prs)
    header(s, "REFERENCES", "参考文献", title_size=24)

    refs_left = [
        "[1] Su, M. et al. Comparative Assessment of Scoring Functions: The CASF-2016 Update. J. Chem. Inf. Model. 2019, 59, 895–913.",
        "[2] Liu, Z. et al. Forging the Basis for Developing Protein–Ligand Interaction Scoring Functions. Acc. Chem. Res. 2017, 50, 302–309.",
        "[3] Bemis, G. W.; Murcko, M. A. The Properties of Known Drugs. 1. Molecular Frameworks. J. Med. Chem. 1996, 39, 2887–2893.",
        "[4] Rogers, D.; Hahn, M. Extended-Connectivity Fingerprints. J. Chem. Inf. Model. 2010, 50, 742–754.",
        "[5] Steinegger, M.; Söding, J. MMseqs2 Enables Sensitive Protein Sequence Searching for the Analysis of Massive Data Sets. Nat. Biotechnol. 2017, 35, 1026–1028.",
        "[6] Wu, Z. et al. MoleculeNet: A Benchmark for Molecular Machine Learning. Chem. Sci. 2018, 9, 513–530.",
        "[7] McNutt, A. T. et al. GNINA 1.3: The Next Increment in Molecular Docking with Deep Learning. J. Cheminform. 2025. DOI: 10.1186/s13321-025-00973-x.",
        "[8] Shen, C. et al. Boosting Protein–Ligand Binding Pose Prediction and Virtual Screening Based on Residue–Atom Distance Likelihood Potential and Graph Transformer. J. Med. Chem. 2022. DOI: 10.1021/acs.jmedchem.2c00991.",
    ]
    refs_right = [
        "[9] A Generalized Protein–Ligand Scoring Framework with Balanced Scoring, Docking, Ranking and Screening Powers (GenScore). Chem. Sci. 2023, 14, 8129–8146.",
        "[10] Moon, S. et al. PIGNet: A Physics-Informed Deep Learning Model toward Generalized Drug–Target Interaction Predictions. Chem. Sci. 2022, 13, 3661–3673.",
        "[11] Moon, S. et al. PIGNet2: A Versatile Deep Learning-Based Protein–Ligand Interaction Prediction Model for Binding Affinity Scoring and Virtual Screening. Digital Discovery 2024. DOI: 10.1039/d3dd00149k.",
        "[12] Trott, O.; Olson, A. J. AutoDock Vina: Improving the Speed and Accuracy of Docking with a New Scoring Function, Efficient Optimization, and Multithreading. J. Comput. Chem. 2010, 31, 455–461.",
        "[13] Buttenschoen, M.; Morris, G. M.; Deane, C. M. PoseBusters: AI-Based Docking Methods Fail to Generate Physically Valid Poses or Generalise to Novel Sequences. Chem. Sci. 2024, 15, 3130–3139.",
        "[14] NextTopDocker: A Large-Scale Docking-Power Benchmark Reveals Limitations of Current End-to-End Machine-Learning Docking and the Strength of Hybrid Rescoring. J. Med. Chem. 2026. DOI: 10.1021/acs.jmedchem.6c01143.",
        "[15] Siebenmorgen, T. et al. MISATO: Machine Learning Dataset of Protein–Ligand Complexes for Structure-Based Drug Discovery. Nat. Comput. Sci. 2024, 4, 367–378.",
        "[16] 本组 QM/MM 电子密度资源与基准论文. 目标期刊 Nature Communications (2026).",
    ]
    for x, refs in ((ML, refs_left), (6.78, refs_right)):
        paras = []
        for r in refs:
            paras.append(para(r, 8.5, INK, line=1.14, space_after=7))
        textbox(s, x, 1.72, 5.72, 4.95, paras)

    source_note(s, "完整证据链、指标复算脚本与哈希清单见 FINAL_20261028/FINAL_REPORT_ZH.md。",
                y=6.70)
    note(s, """
参考文献分三类：基准与数据（[1]–[6]、[15]）、对比方法（[7]–[12]）、
泛化性与物理有效性（[13]、[14]）。

CASF-2016 是本文公开基准的来源；PDBbind 是训练与开发池的来源；Bemis–Murcko
和 ECFP4 是 E2 两层隔离的定义依据；MMseqs2 是受体 40% 簇的计算工具；MoleculeNet
提供了 scaffold split 的方法学先例。

GNINA 1.3、RTMScore、GenScore、PIGNet、PIGNet2 是表 1 的对比方法；Vina 是
所有重打分实验的基线和 Δ-learning 锚点。

PoseBusters 和 NextTopDocker 支持“ML 对接/打分在分布外会失效”的判断，但不是
本文结果的直接来源。最后一条是本组资源论文，本文的所有密度与代理模型都来自它。
""")
    footer(s, PAGE)


# ==========================================================================
# 18 closing
# ==========================================================================
def s_closing(prs):
    s = new_slide(prs)
    rect(s, 0, 0, SW, 0.10, fill=TEAL)
    textbox(s, ML, 2.10, 8.2, 0.30,
            [para("谢谢", 13, TEAL, bold=True, spacing=1.4)])
    textbox(s, ML, 2.45, 10.8, 0.80,
            [para("量子特征不是替代几何，而是补上 Vina 缺的那一块。", 27, INK,
                  bold=True)])
    textbox(s, ML, 3.35, 10.8, 0.62,
            [para("在严格隔离的泛化集上可复现，且不由模型容量解释。", 15, MUTED)])
    rect(s, ML, 4.15, 1.20, 0.035, fill=TEAL)

    stats = [("89.47%", "CASF-2016 L2"), ("69.14%", "E2（405 例）"),
             ("+7.41 pp", "量子增益"), ("7 / 7", "公开 GNN 全部领先")]
    x = ML
    for value, label in stats:
        textbox(s, x, 4.55, 2.55, 0.42,
                [para(value, 18, TEAL_DARK, bold=True)])
        textbox(s, x, 4.98, 2.55, 0.24,
                [para(label, 8.6, MUTED)])
        x += 2.80
    textbox(s, ML, 6.30, CW, 0.32,
            [para("Q & A  ·  2026-10-28", 9.0, MUTED)])
    footer(s, PAGE)
    note(s, """
结束页只留一句话和四个数字。如果只记住一件事：量子特征的价值不在“再添一个
描述符”，而在“Vina 排错的地方提供独立信息”；这个增益在四层隔离集上可复现，
并且被 shuffle/zero 两个容量对照证明不是“多了几列”。

四个数字：CASF 89.47%；E2 69.14%；量子正交增益 +7.41 pp；对 7 个公开 GNN 全部
领先（+20.2 到 +32.4 pp）。同时记住边界：E2 上仍落后 GNINA 6.67 pp。
""")


# ==========================================================================
def build():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    s_title(prs)
    s_docking(prs)
    s_why(prs)
    s_prior(prs)
    s_pipeline(prs)
    s_esp(prs)
    s_nci(prs)
    s_nn(prs)
    s_ranker(prs)
    s_metric(prs)
    s_e2(prs)
    s_results(prs)
    s_baselines(prs)
    s_why_gnn(prs)
    s_ablation(prs)
    s_conclusion(prs)
    s_refs(prs)
    s_closing(prs)
    prs.save(OUT)

    fit_report(prs)
    # dump speaker notes for convenience
    lines = ["# 讲稿（与 PPTX 备注同步）\n"]
    for i, slide in enumerate(prs.slides, start=1):
        lines.append(f"\n## Slide {i:02d}\n")
        lines.append(slide.notes_slide.notes_text_frame.text.strip() + "\n")
    (ROOT / "speaker_notes.md").write_text("".join(lines), encoding="utf-8")
    print("saved:", OUT)
    print("slides:", len(prs.slides))


if __name__ == "__main__":
    build()
