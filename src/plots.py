import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import metrics

REPORT = metrics.RESULTS_DIR.parent / "report"


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=color, ec="#333333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1, color="#333333"))


def pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    box(ax, 0.1, 1.4, 1.6, 0.8, "comment", "#eeeeee")
    box(ax, 2.3, 2.3, 2.6, 0.9, "ruRoBERTa-large\n+ linear head", "#cfe2f3")
    box(ax, 2.3, 0.4, 2.6, 0.9, "TF-IDF char 2-5-grams\n+ LogReg", "#d9ead3")
    box(ax, 5.5, 2.3, 1.2, 0.9, "$p_{tr}$", "#ffffff")
    box(ax, 5.5, 0.4, 1.2, 0.9, "$p_{ch}$", "#ffffff")
    box(ax, 7.2, 1.35, 1.6, 0.9, "$w p_{tr} + (1-w) p_{ch}$", "#fce5cd")
    box(ax, 9.05, 1.4, 0.85, 0.8, "toxic?\n$\\geq 0.5$", "#eeeeee")
    arrow(ax, (1.7, 1.9), (2.3, 2.7))
    arrow(ax, (1.7, 1.7), (2.3, 0.9))
    arrow(ax, (4.9, 2.75), (5.5, 2.75))
    arrow(ax, (4.9, 0.85), (5.5, 0.85))
    arrow(ax, (6.7, 2.75), (7.4, 2.25))
    arrow(ax, (6.7, 0.85), (7.4, 1.35))
    arrow(ax, (8.8, 1.8), (9.05, 1.8))
    fig.tight_layout()
    fig.savefig(REPORT / "pipeline.png", dpi=200)
    plt.close(fig)


def scores():
    table = pd.read_csv(metrics.RESULTS_DIR / "results.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    colors = ["#999999"] * 3 + ["#6fa8dc"] * (len(table) - 4) + ["#e69138"]
    ax.barh(table["model"], table["macro_f1"], xerr=table["macro_f1_std"], color=colors[: len(table)], capsize=3)
    ax.axvline(92.20, color="#cc0000", ls="--", lw=1)
    ax.text(92.25, -0.6, "Smetanin (2020)\nRuBERT 92.20", color="#cc0000", fontsize=8, va="top")
    ax.set_xlim(80, 97)
    ax.set_xlabel("macro F1, %")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(REPORT / "scores.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    scores()
