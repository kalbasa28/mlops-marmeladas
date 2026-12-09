import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml

from gate import gate_failures

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/model.pkl"

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="trained model not found. run dvc repro first")


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL)


@pytest.fixture(scope="module")
def metrics():
    return json.loads((ROOT / "metrics.json").read_text())


def labels(model, *texts: str) -> list[int]:
    return list(model.predict(pd.DataFrame({"text": texts})))


def test_metrics_pass_the_gate(metrics):
    gate = yaml.safe_load((ROOT / "params.yaml").read_text())["gate"]
    assert gate_failures(metrics, gate) == []


def test_insult_is_flagged_and_thanks_is_not(model):
    insult = "You are a moron."
    thanks = "This article was helpful thanks."
    assert labels(model, insult, thanks) == [1, 0]


@pytest.mark.xfail(strict=True, reason="model can not reason about tone")
def test_disguised_insult_and_thanks(model):
    polite_insult = "Thank you, for providing yourself as an example that even the weakest minds are impervious to improvement by education."
    rude_thanks = "I hate how useful this was, it feels stupid and idiotic that I did not stumble upon this sooner. Much obliged, you absolute menace!"
    assert labels(model, polite_insult, rude_thanks) == [1, 0]


def test_capital_letters_do_not_change_the_score(model):
    phrase = "what a stupid thing"
    lower, upper = model.predict_proba(pd.DataFrame({"text": [phrase, phrase.upper()]}))[:, 1]
    assert lower == pytest.approx(upper)


def test_unknown_words_are_not_flagged(model):
    nonsense = "otatIittu l aakjro iygi iA tssa irt,n agtglrsuaeoocokaa dsk sn k oebeoeabuo iatisd fuYakssyaiikasenjs -csdaakumr.r  bess as usatiteeigfr aidetap ojirt t,oi doot n Seu"  # psst key = 6,offset = 7
    assert labels(model, nonsense) == [0]


def test_the_cut_off_was_chosen_on_validation(model, metrics):
    assert 0.5 < model[-1].threshold < 1
    assert metrics["threshold"] == model[-1].threshold
