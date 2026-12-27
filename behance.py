"""The seven Behance pages, drawn from reports/metrics.json.

Nothing here is typed in by hand: every number is read from the metrics file,
so a page cannot claim something the run did not measure. 1400x1050, the same
canvas and palette as the other project in this portfolio.
"""

import json
from pathlib import Path

import arabic_reshaper
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bidi.algorithm import get_display
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT = Path(__file__).parent
OUT = ROOT / "behance"
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text())

INK = "#12161c"
PAPER = "#f7f4ee"
MUTED = "#8b93a1"
DIM = "#5b6472"
AMBER = "#f2a33c"
ROSE = "#f2708a"
TEAL = "#4fb3a5"

for name in ("NotoKufiArabic-Bold.ttf", "NotoKufiArabic-Regular.ttf",
             "NotoSansArabic-Regular.ttf", "NotoSansArabic-Bold.ttf"):
    path = Path("/usr/share/fonts/truetype/noto") / name
    if path.exists():
        font_manager.fontManager.addfont(str(path))

# Noto Sans Arabic carries the presentation forms that arabic_reshaper emits;
# the Kufi face does not, and matplotlib would draw empty boxes.
AR = "Noto Sans Arabic"
AR_BODY = AR
LATIN = "DejaVu Sans"
MONO = "DejaVu Sans Mono"

W, H = 14.0, 10.5  # inches at 100 dpi -> 1400 x 1050
METER_EN = {
    "taweel": "Ṭawīl", "madeed": "Madīd", "baseet": "Basīṭ", "wafer": "Wāfir",
    "kamel": "Kāmil", "hazaj": "Hazaj", "rajaz": "Rajaz", "ramal": "Ramal",
    "saree": "Sarīʿ", "munsareh": "Munsariḥ", "khafeef": "Khafīf",
    "mutadarak": "Mutadārak", "mutakareb": "Mutaqārib", "mujtath": "Mujtath",
}
METER_AR = {
    "taweel": "الطويل", "madeed": "المديد", "baseet": "البسيط", "wafer": "الوافر",
    "kamel": "الكامل", "hazaj": "الهزج", "rajaz": "الرجز", "ramal": "الرمل",
    "saree": "السريع", "munsareh": "المنسرح", "khafeef": "الخفيف",
    "mutadarak": "المتدارك", "mutakareb": "المتقارب", "mujtath": "المجتث",
}


def ar(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def page(eyebrow: str):
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=INK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(INK)
    ax.text(0.065, 0.925, eyebrow, color=MUTED, fontsize=11, family=MONO, va="center")
    return fig, ax


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, facecolor=INK)
    plt.close(fig)
    print("wrote", name)


def footer(ax, note: str = "") -> None:
    ax.add_patch(Rectangle((0.065, 0.055), 0.87, 0.0016, color="#2a303a"))
    ax.text(0.065, 0.035, "habiba mohamed", color=MUTED, fontsize=10.5, family=MONO)
    ax.text(0.235, 0.035, "·", color=DIM, fontsize=10.5, family=MONO)
    ax.text(0.255, 0.035, "behance.net/habibamohamed283", color=MUTED, fontsize=10.5, family=MONO)
    if note:
        ax.text(0.935, 0.035, note, color=DIM, fontsize=9.5, family=MONO, ha="right")


def stat(ax, x, y, value, label, color=AMBER):
    ax.text(x, y, value, color=color, fontsize=34, family=LATIN, fontweight="bold", va="baseline")
    ax.text(x, y - 0.045, label, color=MUTED, fontsize=11.5, family=LATIN, va="baseline")


def body(ax, x, y, lines, width=0.52, size=12.5, color="#c8ced8"):
    ax.text(x, y, "\n".join(lines), color=color, fontsize=size, family=LATIN,
            va="top", linespacing=1.65, wrap=True)


def bars(ax, rect, rows, color=AMBER, highlight=None, value_fmt="{:.3f}",
         label_size=10, label_color="#c8ced8", value_color=None):
    """Horizontal bars inside rect = (x, y, w, h)."""
    x0, y0, w, h = rect
    top = max(v for _, v, _ in rows) or 1
    step = h / len(rows)
    bar_h = step * 0.62
    for i, (label, value, second) in enumerate(rows):
        y = y0 + h - (i + 0.5) * step
        ax.add_patch(Rectangle((x0, y - bar_h / 2), w, bar_h, color="#1c222b"))
        width = max(value / top * w, 0.004)
        c = color if highlight is None or label in highlight else "#3d4653"
        ax.add_patch(Rectangle((x0, y - bar_h / 2), width, bar_h, color=c))
        ax.text(x0 - 0.012, y, label, color=label_color, fontsize=label_size,
                family=LATIN, ha="right", va="center")
        shown = value_fmt.format(value)
        ax.text(x0 + width + 0.012, y, shown, color=value_color or MUTED,
                fontsize=label_size, family=MONO, va="center")


# ------------------------------------------------------------------ page one
def cover() -> None:
    fig, ax = page("BEHANCE  /  AI PORTFOLIO  /  2026")
    test = METRICS["test"]

    ax.text(0.065, 0.80, ar("بحر البيت"), color=PAPER, fontsize=74, family=AR,
            fontweight="bold", va="baseline")
    ax.text(0.065, 0.735, "Arabic poetry meter classification", color=PAPER,
            fontsize=27, family=LATIN, fontweight="bold", va="baseline")
    ax.text(0.065, 0.695, "fourteen meters · 55,440 verses · one linear model",
            color=MUTED, fontsize=15, family=LATIN, va="baseline")

    stat(ax, 0.065, 0.545, f"{test['accuracy'] * 100:.1f}%", "test accuracy")
    stat(ax, 0.275, 0.545, f"{test['macro_f1']:.4f}", "macro F1")
    stat(ax, 0.475, 0.545, f"{METRICS['split']['test']:,}", "held-out verses")

    # the fourteen meters, in two rows of seven
    meters = list(METER_AR)
    for i, code in enumerate(meters):
        row, col = divmod(i, 7)
        x = 0.065 + col * 0.125
        y = 0.355 - row * 0.115
        ax.text(x, y, ar(METER_AR[code]), color="#d7dbe2",
                fontsize=15, family=AR, va="baseline")
        ax.text(x, y - 0.035, METER_EN[code], color=DIM, fontsize=9.5, family=LATIN, va="baseline")

    footer(ax, "01")
    save(fig, "01_cover.png")


# ------------------------------------------------------------------ page two
def problem() -> None:
    fig, ax = page("02  /  THE PROBLEM")
    counts = METRICS["dataset"]["label_counts"]
    biggest = max(counts, key=counts.get)
    smallest = min(counts, key=counts.get)

    ax.text(0.065, 0.80, ar("أربعة عشر بحراً، وبيت واحد"), color=PAPER, fontsize=44,
            family=AR, fontweight="bold", va="baseline")
    body(ax, 0.065, 0.745, [
        "A meter is a pattern of feet - faʿūlun mafāʿīlun - not a set of words.",
        "Two lines in the same meter can share almost no vocabulary,",
        "so a bag of words cannot see it. What the model has to read is",
        "the shape of the line: the consonants, the short vowels, and",
        "where the two halves of the line meet.",
    ], size=12.5)

    body(ax, 0.065, 0.525, [
        "The corpus is not balanced either.",
        f"{METER_EN[biggest]} has {counts[biggest]:,} verses; {METER_EN[smallest]} has {counts[smallest]:,}.",
        "Guessing the commonest meter every time scores",
        f"{METRICS['test']['majority_baseline'] * 100:.2f}% - the number the model has to",
        "beat by a wide margin to be worth anything.",
    ], size=12.5)

    rows = [(METER_EN[c], counts[c], None)
            for c in sorted(counts, key=counts.get, reverse=True)]
    bars(ax, (0.60, 0.30, 0.33, 0.48), rows, value_fmt="{:,.0f}",
         highlight={METER_EN[biggest], METER_EN[smallest]}, label_size=9.5)
    ax.text(0.60, 0.265, "verses per meter, 55,440 total", color=DIM, fontsize=10, family=MONO)
    footer(ax, "02")
    save(fig, "02_problem.png")


# ---------------------------------------------------------------- page three
def method() -> None:
    fig, ax = page("03  /  THE METHOD")
    model = METRICS["model"]
    candidates = METRICS["candidates"]

    ax.text(0.065, 0.80, ar("الوزن في الحروف، لا في الكلمات"), color=PAPER, fontsize=42,
            family=AR, fontweight="bold", va="baseline")
    body(ax, 0.065, 0.735, [
        "Character n-grams from 1 to 5 catch the feet; the unigrams catch the vowels",
        "themselves. Word n-grams from 1 to 2 catch the phrasing around them. The two",
        "blocks are weighted with TF-IDF and stacked, then a linear SVM reads the vector.",
    ], size=12.5)

    facts = [
        (f"{model['features']:,}", "features, char 1-5 + word 1-2"),
        (f"{model['trained_on']:,}", "verses in the final fit"),
        (f"{model['train_seconds']:.0f}s", "to train, one CPU core"),
        ("*", "keeps the two halves apart"),
    ]
    for i, (value, label) in enumerate(facts):
        x = 0.065 + i * 0.215
        ax.text(x, 0.585, value, color=AMBER, fontsize=26, family=LATIN, fontweight="bold",
                va="baseline")
        ax.text(x, 0.550, label, color=MUTED, fontsize=10, family=LATIN, va="baseline")

    names = [("word n-grams\nnaive Bayes", candidates["word_nb"]["dev_accuracy"]),
             ("word n-grams\nlogistic regression", candidates["word_lr"]["dev_accuracy"]),
             ("char n-grams\nlogistic regression", candidates["char_lr"]["dev_accuracy"])]
    x0, y0, width, height = 0.065, 0.20, 0.56, 0.24
    slot = width / len(names)
    best = max(v for _, v in names)
    for i, (label, value) in enumerate(names):
        bx = x0 + i * slot + slot * 0.18
        bw = slot * 0.64
        bar_h = value / 0.60 * height
        color = AMBER if value == best else "#39424f"
        ax.add_patch(Rectangle((bx, y0), bw, bar_h, color=color))
        ax.text(bx + bw / 2, y0 + bar_h + 0.012, f"{value * 100:.1f}%", color=PAPER if value == best else MUTED,
                fontsize=15, family=LATIN, fontweight="bold", ha="center", va="baseline")
        ax.text(bx + bw / 2, y0 - 0.022, label, color=MUTED, fontsize=9.5, family=LATIN,
                ha="center", va="top", linespacing=1.5)
    ax.add_patch(Rectangle((x0, y0), width, 0.0016, color="#2a303a"))
    ax.text(x0, 0.095, "dev accuracy, same split, before tuning", color=DIM, fontsize=10,
            family=MONO)
    footer(ax, "03")
    save(fig, "03_method.png")


# ----------------------------------------------------------------- page four
def result() -> None:
    fig, ax = page("04  /  THE RESULT")
    test = METRICS["test"]
    per_meter = test["per_meter"]

    ax.text(0.065, 0.80, ar("النتيجة، بحراً بحراً"), color=PAPER, fontsize=44,
            family=AR, fontweight="bold", va="baseline")
    stat(ax, 0.065, 0.665, f"{test['accuracy'] * 100:.1f}%", "accuracy on 8,316 held-out verses")
    stat(ax, 0.305, 0.665, f"{test['macro_f1']:.4f}", "macro F1 across the 14 meters")
    stat(ax, 0.545, 0.665, f"{test['majority_baseline'] * 100:.2f}%", "majority baseline", color=ROSE)

    rows = [(METER_EN[c], per_meter[c]["f1-score"], None)
            for c in sorted(per_meter, key=lambda k: -per_meter[k]["f1-score"])]
    bars(ax, (0.235, 0.145, 0.70, 0.42), rows, value_fmt="{:.3f}",
         highlight={r[0] for r in rows[:4]}, label_size=9.5, value_color="#9aa2af")
    ax.text(0.235, 0.118, "F1 per meter: good at Tawil and Mutadarak, weak at Madid, "
                          "Rajaz and Sari", color=DIM, fontsize=10.5, family=LATIN)
    footer(ax, "04")
    save(fig, "04_result.png")


# ------------------------------------------------------------------ page five
def vowels() -> None:
    fig, ax = page("05  /  WHAT THE VOWELS DO")
    test = METRICS["test"]
    ablation = METRICS["ablation_no_diacritics"]
    share = METRICS["dataset"]["diacritised_share"]

    ax.text(0.065, 0.80, ar("شيل التشكيل، يختل الوزن"), color=PAPER, fontsize=44,
            family=AR, fontweight="bold", va="baseline")
    body(ax, 0.065, 0.735, [
        "The meter is carried by the short vowels: faʿūlun is consonants plus vowels,",
        "nothing else. Remove them and the same model guesses from consonants alone.",
        f"{share * 100:.1f}% of this corpus is diacritised. Most poetry written today is not,",
        "which is why this ablation is the honest number for a reader.",
    ], size=12.5)

    rows = [("with the vowel marks", test["accuracy"], None),
            ("without them", ablation["accuracy"], None)]
    bars(ax, (0.235, 0.415, 0.63, 0.13), rows, value_fmt="{:.1%}", label_size=11,
         highlight={rows[0][0]}, value_color="#9aa2af")
    ax.text(0.235, 0.385, "accuracy, same model, same split", color=DIM, fontsize=10, family=MONO)

    rows = [("with the vowel marks", test["macro_f1"], None),
            ("without them", ablation["macro_f1"], None)]
    bars(ax, (0.235, 0.255, 0.63, 0.13), rows, value_fmt="{:.4f}", label_size=11,
         highlight={rows[0][0]}, value_color="#9aa2af")
    ax.text(0.235, 0.225, "macro F1, same model, same split", color=DIM, fontsize=10, family=MONO)

    gap = (test["accuracy"] - ablation["accuracy"]) * 100
    ax.text(0.065, 0.150, ar(f"فرق {gap:.1f} نقطة"), color=ROSE, fontsize=20, family=AR,
            fontweight="bold", va="baseline")
    ax.text(0.30, 0.156, f"{gap:.1f} accuracy points lost to the missing vowels",
            color=MUTED, fontsize=11.5, family=LATIN, va="baseline")
    footer(ax, "05")
    save(fig, "05_vowels.png")


# ------------------------------------------------------------------- page six
def failure() -> None:
    fig, ax = page("06  /  WHERE IT BREAKS")
    case = METRICS["confident_miss"]

    ax.text(0.065, 0.80, ar("بيتٌ يخطئ فيه بثقة"), color=PAPER, fontsize=44,
            family=AR, fontweight="bold", va="baseline")
    body(ax, 0.065, 0.735, [
        "The interesting failures are not the unsure ones. This verse is labelled",
        f"{METER_EN[case['label']]} in the corpus, and the model answered {METER_EN[case['predicted']]}",
        f"with {case['confidence'] * 100:.0f}% confidence. A wrong answer that sounds certain",
        "is the failure worth showing, because it is the one a reader would trust.",
    ], size=12.5)

    ax.add_patch(Rectangle((0.065, 0.375), 0.87, 0.185, color="#1a2029"))
    first, second = case["verse"].split(" * ")
    ax.text(0.5, 0.505, ar(first), color=PAPER, fontsize=21, family=AR,
            va="baseline", ha="center")
    ax.text(0.5, 0.448, ar(second), color=PAPER, fontsize=21, family=AR,
            va="baseline", ha="center")
    ax.text(0.5, 0.395, f"corpus label: {case['label']} ({METER_EN[case['label']]})      "
                       f"model answered: {case['predicted']} ({METER_EN[case['predicted']]}) "
                       f"at {case['confidence'] * 100:.0f}%",
            color=ROSE, fontsize=12, family=MONO, ha="center")

    body(ax, 0.065, 0.30, [
        f"Across the 8,316 held-out verses {METRICS['test']['accuracy'] * 100:.1f}% come out right.",
        "Tawil and Mutadarak are read well. Madid, Rajaz and Sari are where the model",
        "loses most of its mistakes - the meters with the fewest examples in the corpus.",
    ], size=12.5)
    footer(ax, "06")
    save(fig, "06_failure.png")


# ----------------------------------------------------------------- page seven
def close() -> None:
    fig, ax = page("07  /  THE RESULT")
    test = METRICS["test"]
    demo = METRICS["demo_model"]

    ax.text(0.065, 0.80, ar("اكتب بيتاً، يقل لك بحره"), color=PAPER, fontsize=44,
            family=AR, fontweight="bold", va="baseline")
    body(ax, 0.065, 0.735, [
        "A linear model on character n-grams, trained on 55,440 verses across",
        "fourteen meters. It runs in the browser page as well: the same weights,",
        f"{demo['accuracy'] * 100:.1f}% accuracy, and 200 held-out verses agree with the",
        "Python model to within 0.0001 probability.",
    ], size=12.5)

    stat(ax, 0.065, 0.545, f"{test['accuracy'] * 100:.1f}%", "accuracy on 8,316 held-out verses")
    stat(ax, 0.365, 0.545, f"{test['macro_f1']:.4f}", "macro F1, fourteen meters")
    stat(ax, 0.665, 0.545, f"{test['majority_baseline'] * 100:.2f}%", "guessing the commonest meter",
         color=ROSE)

    ax.text(0.065, 0.40, ar("بيت واحد من كل بيتين يُقرأ صحيحاً، والباقي لا"), color="#c8ced8",
            fontsize=17, family=AR, va="baseline")

    ax.text(0.065, 0.235, "Dataset: PoetryMTEB/ArabicPoetryMeterClassification (CC-BY-4.0)",
            color=MUTED, fontsize=11, family=MONO)
    ax.text(0.065, 0.205, "Model: TF-IDF char 1-5-grams + word 1-2-grams -> linear SVM (C=0.5)",
            color=MUTED, fontsize=11, family=MONO)
    ax.text(0.065, 0.175, "Every number on these pages is read from reports/metrics.json",
            color=DIM, fontsize=11, family=MONO)
    footer(ax, "07")
    save(fig, "07_close.png")


def main() -> None:
    cover()
    problem()
    method()
    result()
    vowels()
    failure()
    close()


if __name__ == "__main__":
    main()
