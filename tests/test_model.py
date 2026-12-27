"""The shipped model: it loads, it scores, and it beats the baseline."""

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from normalize import clean, undiacritized

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = ROOT / "data"
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text())

TAWEEL = METRICS["samples"]["taweel"]["verse"]


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(MODELS / "meter_model.joblib")


@pytest.fixture(scope="module")
def probability_model():
    return joblib.load(MODELS / "meter_model_proba.joblib")


def test_model_has_fourteen_meters(pipeline):
    assert len(pipeline.classes_) == 14
    assert METRICS["dataset"]["meters"] == 14


def test_the_recorded_samples_still_come_out_right(probability_model):
    """The examples on the project page have to keep predicting what it says."""
    for meter, sample in METRICS["samples"].items():
        assert probability_model.predict([clean(sample["verse"])])[0] == meter


def test_prediction_is_one_of_the_classes(pipeline):
    prediction = pipeline.predict([clean("قِفا نَبكِ مِن ذِكرى حَبيبٍ وَمَنزِلِ")])[0]
    assert prediction in set(pipeline.classes_)


def test_probabilities_sum_to_one(probability_model):
    probabilities = probability_model.predict_proba([clean(TAWEEL)])[0]
    assert abs(float(probabilities.sum()) - 1.0) < 1e-6


def test_probability_model_agrees_with_the_shipped_model(pipeline, probability_model):
    text = clean(TAWEEL)
    assert pipeline.predict([text])[0] == probability_model.predict([text])[0]


def test_accuracy_on_a_held_out_sample_beats_the_baseline(pipeline):
    test = pd.read_parquet(DATA / "test_split.parquet").sample(n=300, random_state=7)
    predictions = pipeline.predict([clean(t) for t in test["with_diacritics"]])
    accuracy = float((predictions == test["label_name"].to_numpy()).mean())
    baseline = METRICS["test"]["majority_baseline"]
    assert accuracy > baseline * 3, f"{accuracy:.3f} against a {baseline:.3f} baseline"


def test_stripping_diacritics_lowers_the_score(pipeline):
    """The ablation is the point of the project, so it is also a test."""
    test = pd.read_parquet(DATA / "test_split.parquet").sample(n=300, random_state=7)
    labels = test["label_name"].to_numpy()
    with_marks = pipeline.predict([clean(t) for t in test["with_diacritics"]])
    without = pipeline.predict([undiacritized(t) for t in test["with_diacritics"]])
    assert (with_marks == labels).mean() > (without == labels).mean()


def test_metrics_file_records_the_headline_numbers():
    assert 0.5 < METRICS["test"]["accuracy"] < 0.6
    assert METRICS["test"]["macro_f1"] > METRICS["test"]["majority_baseline"]
    assert METRICS["ablation_no_diacritics"]["accuracy"] < METRICS["test"]["accuracy"]
