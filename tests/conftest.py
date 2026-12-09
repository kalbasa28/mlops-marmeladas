import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

import promote
from train import REGISTERED_MODEL_NAME, pipeline

GATE = {"min_f1": 0.60, "max_fpr_identity": 0.35}
FPR_IDENTITY = 0.2


@pytest.fixture
def registry(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("LOAD_ATTEMPTS", "1")
    monkeypatch.setattr(promote, "load_gate", lambda: GATE)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_id=mlflow.create_experiment("test", artifact_location=str(tmp_path / "artifacts")))
    return MlflowClient()


@pytest.fixture
def train_version():
    def train(f1: float) -> str:
        texts = ["you are a stupid idiot", "thank you for the article", "what a moron", "a helpful blog"]
        targets = [1, 0, 1, 0]
        copies = 5
        params = {"C": 1.0, "ngram_max": 1, "min_df": 1, "max_features": 100, "random_seed": 0}
        frame = pd.DataFrame({"text": texts * copies, "target": targets * copies})
        with mlflow.start_run():
            model = pipeline(params).fit(frame[["text"]], frame["target"])
            model.set_params(classifier__threshold=0.5)
            info = mlflow.sklearn.log_model(
                model, name="model", input_example=frame[["text"]].head(2), registered_model_name=REGISTERED_MODEL_NAME
            )
            mlflow.log_metrics({"eval/f1": f1, "eval/fpr_identity": FPR_IDENTITY})
        return str(info.registered_model_version)

    return train
