import numpy as np
import pandas as pd
import pytest

import drift
from heal import DRIFT_SHARE
from simulate_drift import shifted
from train import pipeline

PARAMS = {"C": 1.0, "ngram_max": 1, "min_df": 1, "max_features": 100, "random_seed": 0}
INSULTS = ["idiot", "stupid", "moron", "fool"]
MARKER = "unicorn"
PLAIN = ["thanks", "article", "helpful", MARKER, "council", "budget", "weather", "report"]
SEED = 6700076
BATCH_ROWS = 200


@pytest.fixture(scope="module")
def comments() -> pd.DataFrame:
    count = 1000
    toxic_share = 0.15
    min_words, max_words = 5, 60
    insult_every = 3
    rng = np.random.default_rng(SEED)
    target = (rng.random(count) < toxic_share).astype(int)  # 1000 fake comments, 15% toxicity
    rows = []
    for index, toxic in enumerate(target):
        words = list(rng.choice(PLAIN, size=rng.integers(min_words, max_words)))
        if toxic:
            words[::insult_every] = rng.choice(INSULTS, size=len(words[::insult_every]))
        rows.append(f"Comment {index} " + " ".join(words))
    return pd.DataFrame({"text": rows, "target": target})


@pytest.fixture(scope="module")
def model(comments):
    fitted = pipeline(PARAMS).fit(comments[["text"]], comments["target"])
    return fitted.set_params(classifier__threshold=0.5)


@pytest.fixture
def report(comments, model, tmp_path, monkeypatch):
    comments.to_parquet(tmp_path / "train.parquet", index=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(drift, "REFERENCE", str(tmp_path / "train.parquet"))
    monkeypatch.setattr(drift, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(drift, "load_model", lambda: (model, {}))

    def run(batch: pd.DataFrame, name: str) -> dict[str, float]:
        batch.to_parquet(tmp_path / f"{name}.parquet", index=False)
        return drift.run(str(tmp_path / f"{name}.parquet"), name)

    return run


@pytest.fixture
def batch(comments) -> pd.DataFrame:
    return shifted(comments, BATCH_ROWS, seed=SEED)


def test_shifted_batch_is_half_toxic_short_and_in_capitals(batch):
    toxic_share = 0.5
    max_length = 120
    assert len(batch) == BATCH_ROWS
    assert batch["target"].mean() == toxic_share
    assert batch["text"].str.len().max() <= max_length
    assert (batch["text"] == batch["text"].str.upper()).all()


def test_profile_keeps_no_text(comments, model):
    columns = ["text_length", "word_count", "capital_share", "probability", "predicted"]
    labels = {"ok", "toxic"}
    profile = drift.profile(comments, model)
    assert list(profile.columns) == columns
    assert set(profile["predicted"]) <= labels


def test_a_sample_of_the_training_data_does_not_drift(comments, report):
    sample_rows = 300
    sample = comments.sample(sample_rows, random_state=SEED)
    assert report(sample, "plain")["share"] < DRIFT_SHARE


def test_a_shifted_batch_drifts(batch, report, tmp_path):
    name = "shifted"
    assert report(batch, name)["share"] >= DRIFT_SHARE

    for file in (f"{name}.json", f"{name}.html"):
        assert MARKER not in (tmp_path / file).read_text().lower()
