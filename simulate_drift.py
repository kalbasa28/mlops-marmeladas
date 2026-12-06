import argparse
import json
import os
import time
import urllib.request

import pandas as pd

TEST = "data/processed/test.parquet"
CHUNK = 32


# A batch unlike the training data: half of it toxic (8 % in training), cut short and in capitals
def shifted(test: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    toxic = test[test["target"] == 1].sample(rows // 2, random_state=seed)
    ok = test[test["target"] == 0].sample(rows - len(toxic), random_state=seed)
    batch = pd.concat([toxic, ok]).sample(frac=1, random_state=seed)
    batch["text"] = batch["text"].str.slice(0, 120).str.strip().str.upper()
    return batch


# The batch goes to /predict again and again, so the rate windows of the alert fill up
def send(url: str, texts: list[str], seconds: int) -> int:
    sent, deadline = 0, time.time() + seconds
    while time.time() < deadline:
        for start in range(0, len(texts), CHUNK):
            chunk = texts[start : start + CHUNK]
            body = json.dumps([{"text": text} for text in chunk]).encode()
            request = urllib.request.Request(f"{url}/predict", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()
            sent += len(chunk)
            time.sleep(0.5)
            if time.time() >= deadline:
                break
    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a shifted batch of comments and optionally send it to the API.")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=133707331)
    parser.add_argument("--plain", action="store_true", help="an unchanged sample of the test split, for comparison")
    parser.add_argument("--out", default="reports/batch.parquet")
    parser.add_argument("--url", help="also send the batch to this API, e.g. http://127.0.0.1:8000")
    parser.add_argument("--seconds", type=int, default=420)
    args = parser.parse_args()

    test = pd.read_parquet(TEST)
    batch = test.sample(args.rows, random_state=args.seed) if args.plain else shifted(test, args.rows, args.seed)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    batch.to_parquet(args.out, index=False)
    print(f"{args.out}: {len(batch)} rows, toxic share {batch['target'].mean():.2f}")

    if args.url:
        print(f"sent {send(args.url, batch['text'].tolist(), args.seconds)} comments to {args.url}")


if __name__ == "__main__":
    main()
