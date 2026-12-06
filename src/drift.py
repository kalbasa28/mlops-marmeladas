import argparse
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

MODEL = "models/model.pkl"
REFERENCE = "data/processed/train.parquet"
RUN_ID_FILE = "models/run_id.txt"
REFERENCE_ROWS = 5000
OUT_DIR = "reports"


# What is compared: the shape of the text and what the model says about it, never the text itself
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


# Writes the report and returns how many of the compared columns drifted, and their share
def run(current_file: str, name: str) -> dict[str, float]:
    model = joblib.load(MODEL)
    reference = pd.read_parquet(REFERENCE).sample(REFERENCE_ROWS, random_state=0)
    current = pd.read_parquet(current_file)

    # Evidently 0.7 takes the current data first, the reference second
    snapshot = Report([DataDriftPreset(method="psi")]).run(profile(current, model), profile(reference, model))

    os.makedirs(OUT_DIR, exist_ok=True)
    html, report = Path(OUT_DIR, f"{name}.html"), Path(OUT_DIR, f"{name}.json")
    snapshot.save_html(str(html))
    report.write_text(snapshot.json(), newline="\n")

    # The first metric of the preset counts the columns whose distribution moved
    drifted = snapshot.dict()["metrics"][0]["value"]
    print(f"{html}: {drifted['count']:.0f} drifted columns, share {drifted['share']:.2f}")

    if "MLFLOW_TRACKING_URI" in os.environ:
        mlflow.set_experiment("toxicity-drift")
        with mlflow.start_run(run_name=name):
            with open(RUN_ID_FILE) as f:
                mlflow.set_tag("scored_by_run", f.read().strip())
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
