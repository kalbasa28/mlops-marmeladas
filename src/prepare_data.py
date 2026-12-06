import glob
import os
import sys

import pandas as pd
import yaml

from contract import failed

RAW = "data/raw"
PARAMS_FILE = os.environ.get("PARAMS_FILE", "params.yaml")
OUT_DIR = "data/processed"
TARGET = "target"
# A comment is toxic when at least half of its annotators said so
TOXIC_FROM = 0.5


def load(split: str) -> pd.DataFrame:
    files = sorted(glob.glob(f"{RAW}/{split}-*.parquet"))
    frame = pd.concat([pd.read_parquet(file, columns=["text", "toxicity"]) for file in files], ignore_index=True)

    frame["text"] = frame["text"].str.strip()
    frame[TARGET] = (frame["toxicity"] >= TOXIC_FROM).astype(int)
    frame = frame[frame["text"] != ""].drop_duplicates("text")
    return frame[["text", TARGET]]


def main() -> None:
    with open(PARAMS_FILE) as f:
        params = yaml.safe_load(f)["prepare"]

    test = load("test")
    val = load("validation")
    train = load("train")

    # A text stays in one split only: test first, then validation, then train
    val = val[~val["text"].isin(test["text"])]
    train = train[~train["text"].isin(test["text"]) & ~train["text"].isin(val["text"])]

    # Same toxic share as the full split
    share = params["sample_rows"] / len(train)
    if share < 1:
        train = train.groupby(TARGET).sample(frac=share, random_state=params["random_seed"]).sort_index()

    splits = {"train": train, "val": val, "test": test}
    broken = failed(splits)
    if broken:
        sys.exit(f"Data contract FAILED: {broken}")

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, frame in splits.items():
        frame.reset_index(drop=True).to_parquet(f"{OUT_DIR}/{name}.parquet", index=False)
        print(f"{name}: {len(frame)} rows, toxic share {frame[TARGET].mean():.4f}")


if __name__ == "__main__":
    main()
