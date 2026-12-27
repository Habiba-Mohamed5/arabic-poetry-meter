"""Train the Arabic poetry meter classifier.

Stages (each one caches its output, so a small machine can run them apart):

    python train.py --stage prepare   # build the two text variants, split, vectorise
    python train.py --stage fit       # compare candidates on the dev slice
    python train.py --stage final     # refit the winner, score test, run the ablation
    python train.py --stage reports   # figures and the per-meter table

The headline numbers in the README all come out of reports/metrics.json.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC

import report
from features import char_vectorizer, combined_vectorizer, word_vectorizer
from normalize import undiacritized, verse

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42

METERS = {
    "taweel": "الطويل",
    "madeed": "المديد",
    "baseet": "البسيط",
    "wafer": "الوافر",
    "kamel": "الكامل",
    "hazaj": "الهزج",
    "rajaz": "الرجز",
    "ramal": "الرمل",
    "saree": "السريع",
    "munsareh": "المنسرح",
    "khafeef": "الخفيف",
    "mutadarak": "المتدارك",
    "mutakareb": "المتقارب",
    "mujtath": "المجتث",
}

CANDIDATES = {
    "word_nb": ("word", lambda: MultinomialNB()),
    "word_lr": ("word", lambda: LogisticRegression(max_iter=600, C=4.0, n_jobs=1)),
    "char_lr": ("char", lambda: LogisticRegression(max_iter=600, C=4.0, n_jobs=1)),
    "charword_lr": ("combined", lambda: LogisticRegression(max_iter=600, C=4.0, n_jobs=1)),
    "charword_svc": ("combined", lambda: LinearSVC(C=0.5)),
}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    for frame in (train, test):
        frame["with_diacritics"] = [verse(a, b, keep_diacritics=True)
                                    for a, b in zip(frame.verse_part1, frame.verse_part2)]
        frame["without_diacritics"] = [verse(a, b, keep_diacritics=False)
                                       for a, b in zip(frame.verse_part1, frame.verse_part2)]
    return train, test


def stage_prepare() -> None:
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    train, test = load()
    train, dev = train_test_split(train, test_size=0.15, stratify=train.label_name,
                                  random_state=SEED)
    train.to_parquet(DATA / "train_split.parquet", index=False)
    dev.to_parquet(DATA / "dev_split.parquet", index=False)
    test.to_parquet(DATA / "test_split.parquet", index=False)
    print(f"train {len(train):,}  dev {len(dev):,}  test {len(test):,}  "
          f"meters {train.label_name.nunique()}")

    for variant in ("with_diacritics", "without_diacritics"):
        for kind, build in (("char", char_vectorizer), ("word", word_vectorizer),
                            ("combined", combined_vectorizer)):
            t0 = time.time()
            vectorizer = build()
            X = vectorizer.fit_transform(train[variant])
            sp.save_npz(DATA / f"X_{variant}_{kind}_train.npz", X)
            sp.save_npz(DATA / f"X_{variant}_{kind}_dev.npz",
                        vectorizer.transform(dev[variant]))
            sp.save_npz(DATA / f"X_{variant}_{kind}_test.npz",
                        vectorizer.transform(test[variant]))
            joblib.dump(vectorizer, MODELS / f"vectorizer_{variant}_{kind}.joblib", compress=3)
            print(f"{variant:20s} {kind:9s} {X.shape[1]:7,} features  {time.time()-t0:5.1f}s",
                  flush=True)
    np.save(DATA / "y_train.npy", train.label_name.values)
    np.save(DATA / "y_dev.npy", dev.label_name.values)
    np.save(DATA / "y_test.npy", test.label_name.values)


def stage_fit(only: str | None = None) -> None:
    y_train = np.load(DATA / "y_train.npy", allow_pickle=True)
    y_dev = np.load(DATA / "y_dev.npy", allow_pickle=True)
    path = REPORTS / "candidates.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name, (kind, build) in CANDIDATES.items():
        if only and name != only:
            continue
        X_train = sp.load_npz(DATA / f"X_with_diacritics_{kind}_train.npz")
        X_dev = sp.load_npz(DATA / f"X_with_diacritics_{kind}_dev.npz")
        t0 = time.time()
        clf = build().fit(X_train, y_train)
        pred = clf.predict(X_dev)
        results[name] = {
            "features": kind,
            "dev_accuracy": round(float(accuracy_score(y_dev, pred)), 4),
            "dev_macro_f1": round(float(f1_score(y_dev, pred, average="macro")), 4),
            "fit_seconds": round(time.time() - t0, 1),
        }
        print(f"{name:14s} acc {results[name]['dev_accuracy']:.4f}  "
              f"macro-F1 {results[name]['dev_macro_f1']:.4f}  "
              f"({results[name]['fit_seconds']}s)", flush=True)
        path.write_text(json.dumps(results, indent=2) + "\n")


def _metrics() -> dict:
    path = REPORTS / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _save(metrics: dict) -> None:
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")


def stage_fit_final() -> None:
    """Fit the shipped model on train+dev and score the test split."""
    train = pd.read_parquet(DATA / "train_split.parquet")
    dev = pd.read_parquet(DATA / "dev_split.parquet")
    test = pd.read_parquet(DATA / "test_split.parquet")
    fit_frame = pd.concat([train, dev], ignore_index=True)

    vectorizer = combined_vectorizer()
    t0 = time.time()
    X_fit = vectorizer.fit_transform(fit_frame["with_diacritics"])
    X_test = vectorizer.transform(test["with_diacritics"])
    sp.save_npz(DATA / "X_final_fit.npz", X_fit)
    sp.save_npz(DATA / "X_final_test.npz", X_test)
    clf = LinearSVC(C=0.5).fit(X_fit, fit_frame.label_name)
    fit_seconds = time.time() - t0
    joblib.dump(Pipeline([("features", vectorizer), ("clf", clf)]),
                MODELS / "meter_model.joblib", compress=3)
    joblib.dump(vectorizer, MODELS / "vectorizer_final.joblib", compress=3)

    pred = clf.predict(X_test)
    classes = list(clf.classes_)
    cm = confusion_matrix(test.label_name, pred, labels=classes)
    report_dict = classification_report(test.label_name, pred, labels=classes,
                                        output_dict=True, zero_division=0)
    metrics = _metrics()
    metrics["dataset"] = {
        "name": "PoetryMTEB/ArabicPoetryMeterClassification",
        "url": "https://huggingface.co/datasets/PoetryMTEB/ArabicPoetryMeterClassification",
        "license": "CC-BY-4.0",
        "rows": int(len(fit_frame) + len(test)),
        "meters": len(classes),
        "label_counts": {k: int(v) for k, v in
                         pd.concat([fit_frame, test]).label_name.value_counts().items()},
        "diacritised_share": round(float(
            fit_frame["with_diacritics"].str.contains("[\u064B-\u0652]").mean()), 3),
    }
    metrics["split"] = {"train": int(len(train)), "dev": int(len(dev)),
                        "test": int(len(test)), "seed": SEED}
    metrics["model"] = {
        "name": "TF-IDF char 1-5 + word 1-2 n-grams -> linear SVM (C=0.5)",
        "features": int(X_fit.shape[1]),
        "trained_on": int(X_fit.shape[0]),
        "train_seconds": round(fit_seconds, 1),
    }
    metrics["test"] = {
        "accuracy": round(float(accuracy_score(test.label_name, pred)), 4),
        "macro_f1": round(float(f1_score(test.label_name, pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(test.label_name, pred, average="weighted")), 4),
        "majority_baseline": round(float(test.label_name.value_counts(normalize=True).max()), 4),
        "per_meter": {m: {k: round(float(report_dict[m][k]), 4)
                          for k in ("precision", "recall", "f1-score", "support")}
                      for m in classes},
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }
    metrics["environment"] = {
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "cpu_count": os.cpu_count(), "note": "built on 1 vCPU / 2 GB RAM, no GPU",
    }
    _save(metrics)
    print(f"test accuracy {metrics['test']['accuracy']:.4f}  "
          f"macro-F1 {metrics['test']['macro_f1']:.4f}")


def stage_fit_plain() -> None:
    """The ablation: same pipeline with the vowel marks removed."""
    fit_frame = pd.concat([pd.read_parquet(DATA / "train_split.parquet"),
                           pd.read_parquet(DATA / "dev_split.parquet")], ignore_index=True)
    test = pd.read_parquet(DATA / "test_split.parquet")
    t0 = time.time()
    vectorizer = combined_vectorizer()
    X_fit = vectorizer.fit_transform(fit_frame["without_diacritics"])
    X_test = vectorizer.transform(test["without_diacritics"])
    clf = LinearSVC(C=0.5).fit(X_fit, fit_frame.label_name)
    pred = clf.predict(X_test)
    joblib.dump(Pipeline([("features", vectorizer), ("clf", clf)]),
                MODELS / "meter_model_plain.joblib", compress=3)
    metrics = _metrics()
    metrics["ablation_no_diacritics"] = {
        "accuracy": round(float(accuracy_score(test.label_name, pred)), 4),
        "macro_f1": round(float(f1_score(test.label_name, pred, average="macro")), 4),
        "train_seconds": round(time.time() - t0, 1),
        "note": "same model and split, vowel marks removed from the input",
    }
    _save(metrics)
    print("no diacritics: accuracy "
          f"{metrics['ablation_no_diacritics']['accuracy']:.4f}  "
          f"macro-F1 {metrics['ablation_no_diacritics']['macro_f1']:.4f}")


def stage_proba() -> None:
    """A probability model on the same features, for the browser demo."""
    fit_frame = pd.concat([pd.read_parquet(DATA / "train_split.parquet"),
                           pd.read_parquet(DATA / "dev_split.parquet")], ignore_index=True)
    test = pd.read_parquet(DATA / "test_split.parquet")
    vectorizer = joblib.load(MODELS / "vectorizer_final.joblib")
    X_fit = vectorizer.transform(fit_frame["with_diacritics"])
    X_test = vectorizer.transform(test["with_diacritics"])
    clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4,
                        random_state=0).fit(X_fit, fit_frame.label_name)
    joblib.dump(Pipeline([("features", vectorizer), ("clf", clf)]),
                MODELS / "meter_model_proba.joblib", compress=3)
    pred = clf.predict(X_test)
    metrics = _metrics()
    metrics["probability_model"] = {
        "name": "SGD logistic regression on the same features",
        "accuracy": round(float(accuracy_score(test.label_name, pred)), 4),
        "macro_f1": round(float(f1_score(test.label_name, pred, average="macro")), 4),
        "note": "used by the browser demo, which needs probabilities",
    }
    _save(metrics)
    print("probability model accuracy", metrics["probability_model"]["accuracy"])


def stage_figures() -> None:
    metrics = _metrics()
    classes = metrics["test"]["classes"]
    cm = np.array(metrics["test"]["confusion_matrix"])
    report.confusion_figure(cm, classes, REPORTS / "confusion_matrix.png")
    report.per_meter_figure(metrics["test"]["per_meter"], classes, REPORTS / "per_meter_f1.png")
    report.ablation_figure(metrics, REPORTS / "ablation.png")
    print("wrote figures")


def stage_reports() -> None:
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    test = pd.read_parquet(DATA / "test_split.parquet")
    pipeline = joblib.load(MODELS / "meter_model_proba.joblib")
    proba = pipeline.predict_proba(test["with_diacritics"])
    classes = list(pipeline.classes_)
    pred = np.array(classes)[proba.argmax(axis=1)]
    samples = {}
    for meter in classes:
        mask = (pred == meter) & (test.label_name.values == meter)
        confidence = proba[mask, classes.index(meter)]
        if mask.sum() == 0:
            continue
        best = np.argmax(confidence)
        row = test[mask].iloc[best]
        samples[meter] = {
            "verse": f"{row.verse_part1} * {row.verse_part2}",
            "confidence": round(float(confidence[best]), 3),
        }
    metrics["samples"] = samples

    # the most confident mistake: the failure the Behance page shows
    wrong = pred != test.label_name.values
    confidence_all = proba.max(axis=1)
    pick = int(np.argmax(np.where(wrong, confidence_all, -1)))
    metrics["confident_miss"] = {
        "verse": f"{test.verse_part1.iloc[pick]} * {test.verse_part2.iloc[pick]}",
        "label": str(test.label_name.iloc[pick]),
        "predicted": str(pred[pick]),
        "confidence": round(float(confidence_all[pick]), 3),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    report.meter_samples_figure(samples, REPORTS / "meter_samples.png")
    print("wrote reports/meter_samples.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["prepare", "fit", "fit_final", "fit_plain", "proba",
                             "figures", "reports", "all"])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    stages = (["prepare", "fit", "fit_final", "fit_plain", "proba", "figures", "reports"]
              if args.stage == "all" else [args.stage])
    for stage in stages:
        print(f"\n=== {stage} ===", flush=True)
        if stage == "fit":
            stage_fit(args.model)
            path = REPORTS / "candidates.json"
            metrics_path = REPORTS / "metrics.json"
            if path.exists():
                metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
                metrics["candidates"] = json.loads(path.read_text())
                metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
        else:
            globals()[f"stage_{stage}"]()


if __name__ == "__main__":
    main()
