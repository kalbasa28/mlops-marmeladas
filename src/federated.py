import argparse
import json
import os
import warnings

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from metrics import compute_metrics
from train import TARGET, TRAIN, VAL, cutoff

MODEL = "models/model.pkl"
TEST = "data/processed/test.parquet"
OUT = "reports/federated.json"


# Each site holds one length band of the comments: its readers write differently from the others
def sites(train: pd.DataFrame, count: int) -> list[np.ndarray]:
    return np.array_split(np.argsort(train["text"].str.len().to_numpy(), kind="stable"), count)


# One site trains on its own comments, starting from the shared weights. Only the new weights leave the site
def local_update(x, y, weights: np.ndarray, intercept: float, c: float, steps: int) -> tuple[np.ndarray, float]:
    model = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=steps, warm_start=True)
    model.coef_, model.intercept_, model.classes_ = (
        weights.reshape(1, -1).copy(),
        np.array([intercept]),
        np.array([0, 1]),
    )
    model.fit(x, y)
    return model.coef_[0], float(model.intercept_[0])


# Test metrics of a weight vector, with the cut-off picked on validation as train.py does it
def evaluate(weights: np.ndarray, intercept: float, features: dict, labels: dict) -> dict[str, float]:
    val, test = (expit(features[split] @ weights + intercept) for split in ("val", "test"))
    threshold = cutoff(labels["val"], val)
    metrics = compute_metrics(labels["test"], (test >= threshold).astype(int), test)
    return {name: round(float(metrics[name]), 4) for name in ("f1", "roc_auc")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Federated averaging: sites share model weights, never comments.")
    parser.add_argument("--sites", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-steps", type=int, default=20, help="optimizer steps a site takes per round")
    args = parser.parse_args()
    # A site stops after --local-steps on purpose, long before it converges
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    frames = {"train": pd.read_parquet(TRAIN), "val": pd.read_parquet(VAL), "test": pd.read_parquet(TEST)}
    labels = {split: frame[TARGET].to_numpy() for split, frame in frames.items()}

    # The sites agree on the word list of the served model. A word list holds no comment
    champion = joblib.load(MODEL)
    tfidf = champion.named_steps["features"].named_transformers_["tfidf"]
    classifier = champion[-1].estimator_
    features = {split: tfidf.transform(frame["text"]) for split, frame in frames.items()}
    zeros = np.zeros(features["train"].shape[1])

    results = {"pooled": evaluate(classifier.coef_[0], float(classifier.intercept_[0]), features, labels)}
    print(f"pooled (the served model): {results['pooled']}")

    parts = sites(frames["train"], args.sites)
    for number, rows in enumerate(parts, start=1):
        alone = local_update(
            features["train"][rows], labels["train"][rows], zeros, 0.0, classifier.C, args.rounds * args.local_steps
        )
        results[f"site_{number}_alone"] = evaluate(*alone, features, labels)
        print(f"site {number} alone, {len(rows)} comments: {results[f'site_{number}_alone']}")

    weights, intercept, rounds = zeros, 0.0, []
    for number in range(1, args.rounds + 1):
        updates = [
            local_update(
                features["train"][rows], labels["train"][rows], weights, intercept, classifier.C, args.local_steps
            )
            for rows in parts
        ]
        # FedAvg: the server averages what the sites sent, weighted by how many comments each one has
        sizes = [len(rows) for rows in parts]
        weights = np.average([update[0] for update in updates], axis=0, weights=sizes)
        intercept = float(np.average([update[1] for update in updates], weights=sizes))
        rounds.append(evaluate(weights, intercept, features, labels))
        print(f"round {number}: {rounds[-1]}")

    results["federated"] = rounds[-1]
    results["rounds"] = rounds
    results["numbers_sent_per_site_per_round"] = len(weights) + 1
    print(
        f"federated after {args.rounds} rounds: {results['federated']}, {len(weights) + 1} numbers per site per round"
    )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="\n") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    if "MLFLOW_TRACKING_URI" in os.environ:
        mlflow.set_experiment("toxicity-federated")
        with mlflow.start_run(run_name=f"fedavg-{args.sites}-sites"):
            mlflow.log_params(vars(args))
            for step, metrics in enumerate(rounds, start=1):
                mlflow.log_metrics({f"round/{name}": value for name, value in metrics.items()}, step=step)
            mlflow.log_metrics(
                {f"{who}/{name}": value for who in ("pooled", "federated") for name, value in results[who].items()}
            )
            mlflow.log_artifact(OUT)


if __name__ == "__main__":
    main()
