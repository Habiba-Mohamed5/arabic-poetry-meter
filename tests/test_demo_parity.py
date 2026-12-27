"""The page's scorer must give the same answers as scikit-learn.

demo/app.js is a second implementation of the vectorisers and the linear model,
written for the browser. Two implementations drift; this test is the guard.
It runs demo/parity.mjs, which pushes 200 held-out verses through both.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"


def test_parity_sample_is_present():
    sample = json.loads((DEMO / "parity_sample.json").read_text())
    assert len(sample["texts"]) == 200
    assert len(sample["proba"]) == 200
    assert len(sample["classes"]) == 14


def test_demo_model_file_is_present():
    source = (DEMO / "model.js").read_text()
    assert source.startswith("const MODEL = ")
    assert len(source) < 8_000_000  # the page has to stay loadable


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_and_scikit_learn_agree():
    result = subprocess.run(["node", "parity.mjs"], cwd=DEMO, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "100.0%" in result.stdout
