"""Figures for the poetry-meter project.

Every number is read from reports/metrics.json or passed in by train.py, so a
figure cannot drift away from the measured result.
"""

from pathlib import Path

import arabic_reshaper
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bidi.algorithm import get_display
from matplotlib import font_manager

ARABIC_FONT = "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"
for path in (ARABIC_FONT, "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf"):
    if Path(path).exists():
        font_manager.fontManager.addfont(path)

INK = "#14161a"
MUTED = "#6b7280"
GRID = "#e5e7eb"
ACCENT = "#0f766e"
SAND = "#b45309"

ARABIC_NAMES = {
    "taweel": "الطويل", "madeed": "المديد", "baseet": "البسيط", "wafer": "الوافر",
    "kamel": "الكامل", "hazaj": "الهزج", "rajaz": "الرجز", "ramal": "الرمل",
    "saree": "السريع", "munsareh": "المنسرح", "khafeef": "الخفيف",
    "mutadarak": "المتدارك", "mutakareb": "المتقارب", "mujtath": "المجتث",
}
ENGLISH_NAMES = {
    "taweel": "Ṭawīl", "madeed": "Madīd", "baseet": "Basīṭ", "wafer": "Wāfir",
    "kamel": "Kāmil", "hazaj": "Hazaj", "rajaz": "Rajaz", "ramal": "Ramal",
    "saree": "Sarīʿ", "munsareh": "Munsariḥ", "khafeef": "Khafīf",
    "mutadarak": "Mutadārak", "mutakareb": "Mutaqārib", "mujtath": "Mujtath",
}


def ar(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def _style(ax, title=None, subtitle=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    if title:
        ax.set_title(title, color=INK, fontsize=13, fontweight="bold", loc="left", pad=26)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9,
                va="bottom", ha="left")


def confusion_figure(cm: np.ndarray, classes: list, path: Path) -> None:
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=200)
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            value = norm[i, j]
            if value < 0.01:
                continue
            ax.text(j, i, f"{value*100:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if value > 0.5 else INK,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([f"{c} {ENGLISH_NAMES.get(c, '')}" for c in classes], fontsize=8)
    ax.set_xlabel("predicted meter", color=MUTED, fontsize=9)
    ax.set_ylabel("true meter", color=MUTED, fontsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    _style(ax, "Where the model confuses meters",
           "row percentages on the held-out verses · the diagonal is the answer")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="share of the true meter")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def per_meter_figure(report: dict, classes: list, path: Path) -> None:
    f1 = [report[c]["f1-score"] for c in classes]
    support = [report[c]["support"] for c in classes]
    order = np.argsort(f1)
    classes = [classes[i] for i in order]
    f1 = [f1[i] for i in order]
    support = [support[i] for i in order]
    fig, ax = plt.subplots(figsize=(7.4, 5.2), dpi=200)
    colors = [ACCENT if value >= 0.5 else SAND for value in f1]
    ax.barh(range(len(classes)), f1, color=colors, height=0.7)
    for i, (value, n) in enumerate(zip(f1, support)):
        ax.text(value + 0.01, i, f"{value:.2f}  ({int(n):,} verses)", va="center",
                fontsize=7.5, color=INK)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"{ENGLISH_NAMES.get(c, c)}  ({c})" for c in classes], fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("F1 on the held-out verses", color=MUTED, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax, "Per-meter quality", "14 meters, weakest at the top")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ablation_figure(metrics: dict, path: Path) -> None:
    with_d = metrics["test"]["accuracy"]
    without = metrics["ablation_no_diacritics"]["accuracy"]
    baseline = metrics["test"]["majority_baseline"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
    bars = ax.bar(["with diacritics", "without diacritics", "always guess\nالطويل"],
                  [with_d, without, baseline], color=[ACCENT, SAND, "#cbd5e1"], width=0.55)
    for bar, value in zip(bars, [with_d, without, baseline]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value*100:.1f}%",
                ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_ylim(0, max(with_d, without) * 1.25)
    ax.set_ylabel("accuracy on the test split", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax, "What the vowel marks are worth",
           "same model, same split, diacritics removed from the input")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def meter_samples_figure(samples: dict, path: Path) -> None:
    """One confident, correctly classified verse per meter."""
    meters = [m for m in ENGLISH_NAMES if m in samples]
    rows = len(meters)
    fig, ax = plt.subplots(figsize=(10.4, 0.62 * rows + 1.4), dpi=200)
    ax.axis("off")
    ax.text(0.0, 1.0, "One verse per meter, as the model read it", fontsize=13,
            fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(0.0, 0.965, "highest-confidence correct prediction for each meter",
            fontsize=9, color=MUTED, transform=ax.transAxes)
    for i, meter in enumerate(meters):
        y = 0.92 - i * (0.86 / rows)
        ax.text(0.0, y, ar(ARABIC_NAMES[meter]), fontsize=13, color=ACCENT,
                fontfamily="Noto Sans Arabic", transform=ax.transAxes, va="top")
        ax.text(0.0, y - 0.028, ENGLISH_NAMES[meter], fontsize=7.5, color=MUTED,
                transform=ax.transAxes, va="top")
        verse = samples[meter]["verse"].replace(" * ", "  \u066D  ")
        ax.text(0.16, y, ar(verse[:78] + ("…" if len(verse) > 78 else "")), fontsize=10.5,
                color=INK, fontfamily="Noto Sans Arabic", transform=ax.transAxes, va="top")
        ax.text(0.99, y, f"{samples[meter]['confidence']*100:.0f}%", fontsize=8.5,
                color=MUTED, transform=ax.transAxes, va="top", ha="right")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
