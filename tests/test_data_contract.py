from pathlib import Path

import pandas as pd
import pytest

from contract import checks, failed

PROCESSED = Path(__file__).resolve().parents[1] / "data/processed"


def frame(rows: int = 1000) -> pd.DataFrame:
    toxic_every = 10
    return pd.DataFrame(
        {
            "text": [f"comment number {i}" for i in range(rows)],
            "target": [int(i % toxic_every == 0) for i in range(rows)],
        }
    )


def change(column: str, value) -> pd.DataFrame:
    broken = frame()
    broken[column] = broken[column].astype(object)
    broken.loc[0, column] = value
    return broken


def test_good_frame_passes_every_check():
    minimum_checks = 10
    assert failed({"train": frame()}) == []
    assert len(checks(frame())) >= minimum_checks


@pytest.mark.parametrize(
    "broken, check",
    [
        (frame().assign(extra=1), "columns"),
        (frame(rows=50), "min_rows"),
        (change("text", None), "text_not_null"),
        (change("text", 7), "text_is_string"),
        (change("text", "   "), "text_not_empty"),
        (change("text", " padded "), "text_stripped"),
        (change("text", "x" * 10_001), "text_max_length"),
        (change("text", "comment number 1"), "text_unique"),
        (change("target", None), "target_not_null"),
        (change("target", 2), "target_binary"),
        (change("target", "toxic"), "target_binary"),
        (frame().assign(target=0), "toxic_share"),
    ],
)
def test_broken_frame_fails_its_check(broken, check):
    assert f"train:{check}" in failed({"train": broken})


def test_text_shared_between_splits_fails():
    train, test = frame(), frame()
    test["text"] = "other " + test["text"]
    test.loc[0, "text"] = train.loc[5, "text"]
    assert failed({"train": train, "test": test}) == ["no_shared_text:train:test"]


def test_processed_data_keeps_the_contract():
    if not (PROCESSED / "train.parquet").exists():
        pytest.skip("no processed data here: run dvc repro prepare first")
    splits = {name: pd.read_parquet(PROCESSED / f"{name}.parquet") for name in ("train", "val", "test")}
    assert failed(splits) == []
