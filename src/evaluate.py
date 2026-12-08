import json
import os
import sys

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from metrics import compute_metrics, false_positive_rate

MODEL = "models/model.pkl"
RUN_ID_FILE = "models/run_id.txt"
TEST = "data/processed/test.parquet"
TARGET = "target"
# Identity words for the bias slice
IDENTITY_TERMS = (
    "gay",
    "lesbian",
    "homosexual",
    "transgender",
    "muslim",
    "jew",
    "jewish",
    "christian",
    "black",
    "white",
)
SHORT_TEXT = 200
TOP_TOKENS = 25


def evaluate(model, test: pd.DataFrame) -> tuple[dict[str, float], pd.Series]:
    x, y = test[["text"]], test[TARGET]
    probabilities = model.predict_proba(x)[:, 1]
    preds = model.predict(x)

    identity = test["text"].str.contains(rf"\b(?:{'|'.join(IDENTITY_TERMS)})s?\b", case=False)
    short = test["text"].str.len() < SHORT_TEXT

    metrics = {
        **compute_metrics(y, preds, probabilities),
        "fpr": false_positive_rate(y, preds),
        "fpr_identity": false_positive_rate(y[identity], preds[identity]),
        "f1_short": f1_score(y[short], preds[short]),
        "f1_long": f1_score(y[~short], preds[~short]),
        "threshold": model[-1].threshold,
    }
    return metrics, preds


def log_to_training_run(metrics: dict[str, float], model, y_true: pd.Series, preds) -> None:
    with open(RUN_ID_FILE) as f:
        run_id = f.read().strip()
    client = mlflow.MlflowClient()
    model_id = client.get_run(run_id).outputs.model_outputs[0].model_id
    for name, value in metrics.items():
        client.log_metric(run_id, f"eval/{name}", value, model_id=model_id)

    # Top tokens
    tokens = model.named_steps["features"].named_transformers_["tfidf"].get_feature_names_out()
    weights = pd.Series(model[-1].estimator_.coef_[0], index=tokens).sort_values()
    client.log_dict(
        run_id,
        {"toxic": weights.tail(TOP_TOKENS)[::-1].round(3).to_dict(), "ok": weights.head(TOP_TOKENS).round(3).to_dict()},
        "eval/top_tokens.json",
    )
    client.log_dict(
        run_id,
        {"labels": [0, 1], "matrix": confusion_matrix(y_true, preds).tolist()},
        "eval/confusion_matrix.json",
    )


def main() -> None:
    if "MLFLOW_TRACKING_URI" not in os.environ:
        sys.exit("MLFLOW_TRACKING_URI is not set, e.g. export MLFLOW_TRACKING_URI=http://127.0.0.1:5001")

    model = joblib.load(MODEL)
    test = pd.read_parquet(TEST)

    metrics, preds = evaluate(model, test)
    with open("metrics.json", "w", newline="\n") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    print(json.dumps(metrics, indent=2))

    log_to_training_run(metrics, model, test[TARGET], preds)


if __name__ == "__main__":
    main()
