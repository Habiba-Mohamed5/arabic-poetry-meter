"""Export the probability model so the browser can run it with no server.

The page runs the same TF-IDF + SGD logistic regression as
`models/meter_model_proba.joblib`, cut down to its 25,000 strongest features so
the weights fit in a script tag. `demo/parity.mjs` checks that the JavaScript
reproduces scikit-learn's probabilities on held-out verses.

    python export_demo.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score

from features import char_vectorizer, word_vectorizer

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
DEMO = ROOT / "demo"
KEEP = 25_000
COEF_SCALE = 10_000


def main() -> None:
    pipeline = joblib.load(MODELS / "meter_model_proba.joblib")
    union = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    char_full, word_full = (block for _, block in union.transformer_list)

    strength = np.abs(clf.coef_).max(axis=0)
    keep = set(np.concatenate([char_full.get_feature_names_out(),
                               word_full.get_feature_names_out()])[
        np.argsort(strength)[::-1][:KEEP]].tolist())
    keep_char = [n for n in char_full.get_feature_names_out() if n in keep]
    keep_word = [n for n in word_full.get_feature_names_out() if n in keep]

    fit_frame = pd.concat([pd.read_parquet(DATA / "train_split.parquet"),
                           pd.read_parquet(DATA / "dev_split.parquet")], ignore_index=True)
    test = pd.read_parquet(DATA / "test_split.parquet")

    char_vec = char_vectorizer(vocabulary=keep_char, min_df=1, max_features=None)
    word_vec = word_vectorizer(vocabulary=keep_word, min_df=1, max_features=None)
    X_fit = sp.hstack([char_vec.fit_transform(fit_frame["with_diacritics"]),
                       word_vec.fit_transform(fit_frame["with_diacritics"])]).tocsr()
    X_test = sp.hstack([char_vec.transform(test["with_diacritics"]),
                        word_vec.transform(test["with_diacritics"])]).tocsr()
    demo_clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4,
                             random_state=0).fit(X_fit, fit_frame.label_name)

    pred = demo_clf.predict(X_test)
    accuracy = float(accuracy_score(test.label_name, pred))
    macro_f1 = float(f1_score(test.label_name, pred, average="macro"))
    print(f"demo model ({X_fit.shape[1]:,} features): accuracy {accuracy:.4f} "
          f"macro-F1 {macro_f1:.4f}")

    model = {
        "classes": [str(c) for c in demo_clf.classes_],
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "test_rows": int(len(test)),
        "features": int(X_fit.shape[1]),
        "intercept": np.round(demo_clf.intercept_, 4).tolist(),
        # coefficients are stored as integers to keep the file small;
        # the page divides by coef_scale before scoring
        "coef_scale": COEF_SCALE,
        "coef": np.rint(demo_clf.coef_ * COEF_SCALE).astype(np.int32).tolist(),
        "char": {"index": {n: i for i, n in enumerate(char_vec.get_feature_names_out())},
                 "idf": np.round(char_vec.idf_, 4).tolist()},
        "word": {"index": {n: i for i, n in enumerate(word_vec.get_feature_names_out())},
                 "idf": np.round(word_vec.idf_, 4).tolist()},
    }
    DEMO.mkdir(exist_ok=True)
    payload = "const MODEL = " + json.dumps(model, ensure_ascii=False) + ";\n"
    (DEMO / "model.js").write_text(payload)
    print(f"wrote demo/model.js ({len(payload)/1e6:.2f} MB)")

    sample = test.sample(n=200, random_state=11)
    X_sample = sp.hstack([char_vec.transform(sample["with_diacritics"]),
                          word_vec.transform(sample["with_diacritics"])]).tocsr()
    proba = demo_clf.predict_proba(X_sample)
    (DEMO / "parity_sample.json").write_text(json.dumps({
        "texts": sample["with_diacritics"].tolist(),
        "proba": np.round(proba, 6).tolist(),
        "classes": [str(c) for c in demo_clf.classes_],
    }, ensure_ascii=False) + "\n")
    print("wrote demo/parity_sample.json")

    metrics_path = ROOT / "reports" / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["demo_model"] = {
        "features": int(X_fit.shape[1]),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "note": "top 25k features of the same model, runs in the browser",
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
