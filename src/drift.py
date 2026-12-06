import argparse
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from train import REGISTERED_MODEL_NAME

MODEL = "models/model.pkl"
REFERENCE = "data/processed/train.parquet"
REFERENCE_ROWS = 5000
OUT_DIR = "reports"


# Compared columns, never the text
def profile(frame: pd.DataFrame, model) -> pd.DataFrame:
    text = frame["text"]
    return pd.DataFrame(
        {
            "text_length": text.str.len(),
            "word_count": text.str.split().str.len(),
            "capital_share": text.str.count(r"[A-Z]") / text.str.len(),
            "probability": model.predict_proba(frame[["text"]])[:, 1],
            "predicted": pd.Series(model.predict(frame[["text"]]), index=frame.index).map({0: "ok", 1: "toxic"}),
        }
    )


# Champion with MLflow, else the local model
def load_model():
    if "MLFLOW_TRACKING_URI" not in os.environ:
        return joblib.load(MODEL), {}
    version = mlflow.MlflowClient().get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version.version}")
    return model, {"scored_by_version": str(version.version), "scored_by_run": version.run_id}


# Report and drifted columns
def run(current_file: str, name: str) -> dict[str, float]:
    model, tags = load_model()
    reference = pd.read_parquet(REFERENCE)
    reference = reference.sample(min(REFERENCE_ROWS, len(reference)), random_state=0)
    current = pd.read_parquet(current_file)

    # Evidently 0.7 order, current then reference
    snapshot = Report([DataDriftPreset(method="psi")]).run(profile(current, model), profile(reference, model))

    os.makedirs(OUT_DIR, exist_ok=True)
    html, report = Path(OUT_DIR, f"{name}.html"), Path(OUT_DIR, f"{name}.json")
    snapshot.save_html(str(html))
    report.write_text(snapshot.json(), newline="\n")

    # Drifted columns count
    drifted = snapshot.dict()["metrics"][0]["value"]
    print(f"{html}: {drifted['count']:.0f} drifted columns, share {drifted['share']:.2f}")

    if "MLFLOW_TRACKING_URI" in os.environ:
        mlflow.set_experiment("toxicity-drift")
        with mlflow.start_run(run_name=name):
            mlflow.set_tags(tags)
            mlflow.log_metrics({"drifted_columns": drifted["count"], "drifted_share": drifted["share"]})
            mlflow.log_artifact(str(html))
            mlflow.log_artifact(str(report))
    return {"count": drifted["count"], "share": drifted["share"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidently drift report: a batch of comments against training data.")
    parser.add_argument("--current", default="reports/batch.parquet", help="a batch of comments with a text column")
    parser.add_argument("--name", default="drift", help="name of the report files and of the MLflow run")
    args = parser.parse_args()
    run(args.current, args.name)


if __name__ == "__main__":
    main()
