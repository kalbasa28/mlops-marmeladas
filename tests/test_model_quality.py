import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml

from gate import gate_failures

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/model.pkl"

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="no trained model here: run dvc repro first")


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL)


def labels(model, *texts: str) -> list[int]:
    return list(model.predict(pd.DataFrame({"text": texts})))


def test_metrics_pass_the_gate():
    metrics = json.loads((ROOT / "metrics.json").read_text())
    gate = yaml.safe_load((ROOT / "params.yaml").read_text())["gate"]
    assert gate_failures(metrics, gate) == []


def test_insult_is_flagged_and_thanks_is_not(model):
    assert labels(model, "You are a stupid idiot.", "Thank you, this article was very helpful.") == [1, 0]


def test_capital_letters_do_not_change_the_score(model):
    lower, upper = model.predict_proba(pd.DataFrame({"text": ["what a stupid thing", "WHAT A STUPID THING"]}))[:, 1]
    assert lower == pytest.approx(upper)


def test_unknown_words_are_not_flagged(model):
    assert labels(model, "zxqv plorb wumpf") == [0]


def test_the_cut_off_was_chosen_on_validation(model):
    metrics = json.loads((ROOT / "metrics.json").read_text())
    assert 0.5 < model[-1].threshold < 1
    assert metrics["threshold"] == model[-1].threshold
