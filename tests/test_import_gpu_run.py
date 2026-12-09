import mlflow
import pandas as pd
from mlflow import MlflowClient

import import_gpu_run
import promote
from train import REGISTERED_MODEL_NAME, pipeline


def gpu_vm_folder(tmp_path, dest_uri: str):
    """A folder shaped like gs://<project_id>-training-runs/gpu-train-<run id>-<attempt>/."""
    folder = tmp_path / "gpu-train-1-1"
    folder.mkdir()
    mlflow.set_tracking_uri(f"sqlite:///{folder}/mlflow.db")
    mlflow.set_experiment(
        experiment_id=mlflow.create_experiment("toxicity-gpu", artifact_location=str(folder / "artifacts"))
    )
    frame = pd.DataFrame({"text": ["you are a stupid idiot", "thank you for the article"] * 5, "target": [1, 0] * 5})
    params = {"C": 1.0, "ngram_max": 1, "min_df": 1, "max_features": 100, "random_seed": 0}
    with mlflow.start_run(run_name="gpu") as run:
        mlflow.log_params(params)
        mlflow.set_tag("git_commit", "abc")
        model = pipeline(params).fit(frame[["text"]], frame["target"])
        model.set_params(classifier__threshold=0.5)
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=REGISTERED_MODEL_NAME)
        mlflow.log_metrics({"eval/f1": 0.7, "eval/fpr_identity": 0.2}, model_id=info.model_id)
        for step in range(3):
            mlflow.log_metric("system/gpu_0_utilization_percentage", step, step=step)
    (folder / "run_id.txt").write_text(run.info.run_id + "\n")
    (folder / "train.log").write_text("done\n")
    mlflow.set_tracking_uri(dest_uri)
    return folder, run.info.run_id


def test_a_gpu_run_lands_on_the_team_server_and_can_be_promoted(registry, tmp_path):
    folder, source_run_id = gpu_vm_folder(tmp_path, mlflow.get_tracking_uri())

    run_id = import_gpu_run.import_run(folder, "gs://bucket/gpu-train-1-1", registry)

    run = registry.get_run(run_id)
    assert run.data.params["C"] == "1.0"
    assert run.data.tags["git_commit"] == "abc"
    assert run.data.tags[import_gpu_run.SOURCE_RUN_TAG] == source_run_id
    assert len(registry.get_metric_history(run_id, "system/gpu_0_utilization_percentage")) == 3
    assert "gpu_vm/train.log" in [a.path for a in registry.list_artifacts(run_id, "gpu_vm")]

    version = registry.search_model_versions(f"run_id = '{run_id}'")[0].version
    promote.promote(registry, version, "tester")
    assert registry.get_model_version_by_alias(REGISTERED_MODEL_NAME, promote.ALIAS).run_id == run_id
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@{promote.ALIAS}")
    assert model.predict(pd.DataFrame({"text": ["you are a stupid idiot"]}))[0] == 1


def test_importing_twice_keeps_one_run(registry, tmp_path):
    folder, _ = gpu_vm_folder(tmp_path, mlflow.get_tracking_uri())

    first = import_gpu_run.import_run(folder, "gs://bucket/gpu-train-1-1", registry)
    second = import_gpu_run.import_run(folder, "gs://bucket/gpu-train-1-1", registry)

    assert first == second
    assert len(registry.search_model_versions(f"name = '{REGISTERED_MODEL_NAME}'")) == 1


def test_metric_history_is_not_reduced_to_the_last_value(registry, tmp_path):
    folder, source_run_id = gpu_vm_folder(tmp_path, mlflow.get_tracking_uri())
    source = MlflowClient(tracking_uri=f"sqlite:///{folder}/mlflow.db")

    history = import_gpu_run.metric_history(source, source_run_id, ["system/gpu_0_utilization_percentage"])

    assert [m.value for m in history] == [0, 1, 2]
