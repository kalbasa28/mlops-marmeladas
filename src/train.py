import os
import subprocess
import sys

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.data.pandas_dataset import from_pandas
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline

from metrics import compute_metrics

PARAMS_FILE = os.environ.get("PARAMS_FILE", "params.yaml")
RAW_DVC_FILE = "data/raw.dvc"
TRAIN = "data/processed/train.parquet"
VAL = "data/processed/val.parquet"
TARGET = "target"
MODEL = "models/model.pkl"
REGISTERED_MODEL_NAME = "toxicity"


def git_commit() -> str:
    return os.environ.get("GIT_COMMIT") or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def dvc_raw_md5() -> str:
    with open(RAW_DVC_FILE) as f:
        return yaml.safe_load(f)["outs"][0]["md5"]


def flatten_params(all_params: dict) -> dict:
    return {f"{section}.{key}": value for section, values in all_params.items() for key, value in values.items()}


# The "text" column in, the probability of toxic and the label out.
# FixedThresholdClassifier keeps the cut-off inside the model, so predict() uses it everywhere
def pipeline(params: dict) -> Pipeline:
    tfidf = TfidfVectorizer(
        ngram_range=(1, params["ngram_max"]),
        min_df=params["min_df"],
        max_features=params["max_features"],
        sublinear_tf=True,
    )
    classifier = LogisticRegression(
        C=params["C"],
        class_weight="balanced",
        solver="liblinear",
        random_state=params["random_seed"],
    )
    return Pipeline(
        [
            ("features", ColumnTransformer([("tfidf", tfidf, "text")])),
            ("classifier", FixedThresholdClassifier(classifier)),
        ]
    )


# The cut-off with the best F1 on the validation split.
# Balanced class weights push the probabilities up, so 0.5 flags too many comments
def cutoff(y_true, probabilities) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return round(float(thresholds[f1[:-1].argmax()]), 2)


def fit(params: dict, train: pd.DataFrame, val: pd.DataFrame) -> tuple[Pipeline, float]:
    model = pipeline(params).fit(train[["text"]], train[TARGET])
    threshold = cutoff(val[TARGET], model.predict_proba(val[["text"]])[:, 1])
    model.set_params(classifier__threshold=threshold)
    return model, threshold


def main() -> None:
    if "MLFLOW_TRACKING_URI" not in os.environ:
        sys.exit("MLFLOW_TRACKING_URI is not set, e.g. export MLFLOW_TRACKING_URI=http://127.0.0.1:5001")

    with open(PARAMS_FILE) as f:
        all_params = yaml.safe_load(f)
    params = all_params["train"]

    train = pd.read_parquet(TRAIN)
    val = pd.read_parquet(VAL)

    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "toxicity"))
    run_name = f"tfidf-lr-C{params['C']}-n{params['ngram_max']}-f{params['max_features']}"

    mlflow.set_system_metrics_sampling_interval(1)
    with mlflow.start_run(run_name=run_name, log_system_metrics=True) as run:
        mlflow.log_params(flatten_params(all_params))
        mlflow.set_tags(
            {
                "git_commit": git_commit(),
                "dvc_raw_md5": dvc_raw_md5(),
                "model_family": "TfidfVectorizer+LogisticRegression",
                "seed.prepare": all_params["prepare"]["random_seed"],
                "seed.train": params["random_seed"],
                "params_file": PARAMS_FILE,
            }
        )
        mlflow.log_input(from_pandas(train, source=TRAIN, targets=TARGET, name="train"), context="training")
        mlflow.log_input(from_pandas(val, source=VAL, targets=TARGET, name="val"), context="validation")

        model, threshold = fit(params, train, val)

        # One model call: the label is the probability against the cut-off, as predict() does it
        scores = model.predict_proba(train[["text"]])[:, 1]
        train_metrics = {
            f"train/{name}": value
            for name, value in compute_metrics(train[TARGET], (scores >= threshold).astype(int), scores).items()
        }

        info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=train[["text"]].head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, MODEL)
        mlflow.log_metrics(
            {**train_metrics, "threshold": threshold, "model_size_mb": os.path.getsize(MODEL) / 1e6},
            model_id=info.model_id,
        )
        with open("models/run_id.txt", "w", newline="\n") as f:
            f.write(run.info.run_id + "\n")

        print(f"run_id={run.info.run_id} threshold={threshold} {train_metrics}")


if __name__ == "__main__":
    main()
