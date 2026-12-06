#!/usr/bin/env python3
"""Figures for the quantum-feature pose-rescoring deck.

All numbers are taken from FINAL_REPORT_ZH.md / evidence/*.json.
Chart labels are English on purpose: the deck text is Chinese, the
figures follow the usual journal convention.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#16233A"
MUTED = "#5B6675"
TEAL = "#0F766E"
TEAL_L = "#7FB8B2"
AMBER = "#B45309"
GREY = "#A7B0BA"
GREY_D = "#6B7480"
RULE = "#D8DDE3"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": RULE,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "text.color": INK,
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis=grid_axis, color=RULE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------
# 1. E2 input ablation, three small panels
# --------------------------------------------------------------------------
def fig_ablation():
    panels = [
        ("Only Vina", [("V", 57.78, GREY), ("V + Q", 65.19, TEAL)]),
        ("All geometry", [("V + Ge + Gr", 66.42, GREY), ("+ Q", 70.12, TEAL)]),
        ("Capacity controls", [("+ Q", 70.12, TEAL),
                               ("shuffled", 67.16, TEAL_L),
                               ("zeroed", 66.42, TEAL_L)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), sharex=True)
    for ax, (title, rows) in zip(axes, panels):
        labels = [r[0] for r in rows][::-1]
        vals = [r[1] for r in rows][::-1]
        cols = [r[2] for r in rows][::-1]
        bars = ax.barh(labels, vals, color=cols, height=0.52, zorder=3,
                       edgecolor="white", linewidth=0.6)
        for bar, value in zip(bars, vals):
            ax.text(value + 0.45, bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}", va="center", ha="left", fontsize=8.6,
                    color=INK)
        ax.set_title(title, loc="left", fontsize=9.4, color=INK,
                     fontweight="bold", pad=7)
        ax.set_xlim(52, 74)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.tick_params(axis="y", length=0, labelsize=8.6)
        ax.tick_params(axis="x", labelsize=7.6, length=2)
        clean(ax, "x")
    axes[0].set_xlabel("E2 Top-1 (%)", fontsize=7.8, labelpad=6)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.86, bottom=0.18,
                        wspace=0.18)
    fig.savefig(OUT / "fig_ablation.png", transparent=False,
                facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Two benchmarks, method comparison
# --------------------------------------------------------------------------
def fig_benchmarks():
    methods = ["Ours (VG2QI)", "GNINA 1.3", "Vina",
               "GenScore ens.", "RTMScore ens.", "PIGNet", "PIGNet2"]
    casf = [89.47, 90.18, 85.26, 91.23, 89.82, 87.72, 72.98]
    e2 = [69.14, 75.80, 54.57, 48.64, 48.89, 42.96, 36.79]
    colors = [TEAL, INK, AMBER, GREY, GREY, GREY, GREY]

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3))
    for ax, values, title, xlim in (
            (axes[0], casf, "CASF-2016 L2  (n = 285)", (60, 96)),
            (axes[1], e2, "Four-layer isolation set E2  (n = 405)", (30, 82))):
        y = list(range(len(methods)))[::-1]
        bars = ax.barh(y, values, color=colors, height=0.56, zorder=3,
                       edgecolor="white", linewidth=0.6)
        for yy, value in zip(y, values):
            ax.text(value + (0.9 if xlim[1] > 90 else 1.0), yy,
                    f"{value:.2f}", va="center", ha="left", fontsize=8.2,
                    color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(methods if ax is axes[0] else [""] * len(methods),
                           fontsize=8.4)
        ax.set_title(title, loc="left", fontsize=9.2, color=INK,
                     fontweight="bold", pad=7)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(methods) - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=7.6, length=2)
        clean(ax, "x")
    axes[0].set_xlabel("Top-1 success (%)", fontsize=7.8, labelpad=6)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.87, bottom=0.18,
                        wspace=0.10)
    fig.savefig(OUT / "fig_benchmarks.png", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Dumbbell: CASF -> E2 drop
# --------------------------------------------------------------------------
def fig_drop():
    rows = [
        ("GNINA 1.3", 90.18, 75.80),
        ("Ours (VG2QI)", 89.47, 69.14),
        ("Vina", 85.26, 54.57),
        ("GenScore ens.", 91.23, 48.64),
        ("RTMScore ens.", 89.82, 48.89),
        ("PIGNet", 87.72, 42.96),
        ("PIGNet2 ens.", 77.19, 44.44),
    ]
    # order by E2, best at top
    rows = sorted(rows, key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(7.35, 3.35))
    for i, (name, a, b) in enumerate(rows):
        ax.plot([b, a], [i, i], color=RULE, linewidth=4.2,
                solid_capstyle="round", zorder=2)
        ax.scatter([a], [i], s=42, facecolor="white", edgecolor=INK,
                   linewidth=1.3, zorder=4)
        ax.scatter([b], [i], s=46, color=TEAL, zorder=5)
        ax.text(max(a, b) + 1.1, i, f"−{a - b:.1f} pp", va="center",
                fontsize=8.3, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax.set_xlim(38, 101)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xlabel("Top-1 success (%)", fontsize=7.8, labelpad=6)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7.6, length=2)
    clean(ax, "x")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                   markeredgecolor=INK, markersize=6, label="CASF-2016 (in-distribution)"),
        plt.Line2D([], [], marker="o", linestyle="", color=TEAL,
                   markersize=6.5, label="E2 (four-layer isolation)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.31),
              ncol=2, frameon=False, fontsize=7.8, handletextpad=0.4,
              columnspacing=1.2)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.965, bottom=0.27)
    fig.savefig(OUT / "fig_drop.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_ablation()
    fig_benchmarks()
    fig_drop()
    print("figures written to", OUT)
