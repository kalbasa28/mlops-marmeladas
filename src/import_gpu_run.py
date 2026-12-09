"""Copy a GPU training run from its Google Cloud Storage folder into the team MLflow server.

The GPU VM (gcp/gpu-train.sh) logs to a throwaway MLflow server and uploads its SQLite file and artifacts to
gs://<project_id>-training-runs/gpu-train-<run id>-<attempt>/. This script recreates that run on the server in
MLFLOW_TRACKING_URI: params, tags, the full metric history (including system/gpu_*), datasets, artifacts, the logged
model, and a new version of the registered model. It does not move @champion: promote that version with
src/promote.py like any other.

    python src/import_gpu_run.py gs://mlops-marmeladas-training-runs/gpu-train-48133535351-1
"""

import argparse
import contextlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import DatasetInput, LoggedModelOutput, Metric, Param
from mlflow.exceptions import MlflowException

from train import REGISTERED_MODEL_NAME

SOURCE_TAG = "gpu_train.source"  # the GCS folder (or local folder) the run came from
SOURCE_RUN_TAG = "gpu_train.source_run_id"  # the run's id on the VM's MLflow
SKIPPED_TAGS = {"mlflow.modelVersions"}  # refers to the VM's registry
VM_FILES = ["metrics.json", "nvidia-smi.txt", "train.log", "status"]
BATCH = 1000  # MLflow's limit of metrics per log_batch


def download(source: str, into: Path) -> Path:
    subprocess.run(["gcloud", "storage", "cp", "--recursive", source.rstrip("/"), str(into)], check=True)
    return into / source.rstrip("/").rsplit("/", 1)[-1]


def local_path(folder: Path, uri: str) -> Path:
    """Where an artifact URI of the VM's server is inside the downloaded folder."""
    if uri.startswith("mlflow-artifacts:/"):
        return folder / "artifacts" / uri.removeprefix("mlflow-artifacts:/")
    return Path(uri.removeprefix("file://"))


def already_imported(dest: MlflowClient, experiment_id: str, source_run_id: str) -> str | None:
    runs = dest.search_runs([experiment_id], filter_string=f"tags.`{SOURCE_RUN_TAG}` = '{source_run_id}'")
    return runs[0].info.run_id if runs else None


def metric_history(source: MlflowClient, run_id: str, keys) -> list[Metric]:
    return [m for key in keys for m in source.get_metric_history(run_id, key)]


def import_run(folder: Path, origin: str, dest: MlflowClient, register: bool = True) -> str:
    source = MlflowClient(tracking_uri=f"sqlite:///{folder / 'mlflow.db'}")
    run_id = (folder / "run_id.txt").read_text().strip()
    run = source.get_run(run_id)
    experiment_name = source.get_experiment(run.info.experiment_id).name

    experiment = dest.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else dest.create_experiment(experiment_name)
    if done := already_imported(dest, experiment_id, run_id):
        print(f"Already imported as run {done}, nothing to do")
        return done

    tags = {k: v for k, v in run.data.tags.items() if k not in SKIPPED_TAGS}
    new = dest.create_run(
        experiment_id,
        start_time=run.info.start_time,
        tags={**tags, SOURCE_TAG: origin, SOURCE_RUN_TAG: run_id},
        run_name=run.info.run_name,
    )
    new_id = new.info.run_id
    dest.log_batch(new_id, params=[Param(k, v) for k, v in run.data.params.items()])
    if run.inputs.dataset_inputs:
        dest.log_inputs(new_id, datasets=[DatasetInput(d.dataset, d.tags) for d in run.inputs.dataset_inputs])

    # The logged model, re-created so its id is the team server's
    model_ids = {}
    for output in run.outputs.model_outputs if run.outputs else []:
        model = source.get_logged_model(output.model_id)
        new_model = dest.create_logged_model(
            experiment_id,
            name=model.name,
            source_run_id=new_id,
            tags={k: v for k, v in model.tags.items() if k not in SKIPPED_TAGS},
            params=model.params,
            model_type=model.model_type,
        )
        dest.log_model_artifacts(new_model.model_id, str(local_path(folder, model.artifact_location)))
        dest.finalize_logged_model(new_model.model_id, "READY")
        dest.log_outputs(new_id, [LoggedModelOutput(new_model.model_id, output.step)])
        model_ids[output.model_id] = new_model.model_id

    # Metrics with their full history; the ones logged against the model stay linked to it
    linked = {}
    for old_id, new_model_id in model_ids.items():
        for m in source.get_logged_model(old_id).metrics or []:
            linked[(m.key, m.timestamp, m.step)] = (new_model_id, m.dataset_name, m.dataset_digest)
    metrics = []
    for m in metric_history(source, run_id, run.data.metrics):
        model_id, dataset_name, dataset_digest = linked.get((m.key, m.timestamp, m.step), (None, None, None))
        metrics.append(Metric(m.key, m.value, m.timestamp, m.step, model_id, dataset_name, dataset_digest))
    for start in range(0, len(metrics), BATCH):
        dest.log_batch(new_id, metrics=metrics[start : start + BATCH])

    # Run artifacts (eval/*) and the VM's own files
    artifacts = local_path(folder, run.info.artifact_uri)
    if artifacts.is_dir():
        dest.log_artifacts(new_id, str(artifacts))
    for name in VM_FILES:
        if (folder / name).is_file():
            dest.log_artifact(new_id, str(folder / name), artifact_path="gpu_vm")

    dest.set_terminated(new_id, status=run.info.status, end_time=run.info.end_time)

    if register:
        for new_model_id in model_ids.values():
            with contextlib.suppress(MlflowException):  # it exists already
                dest.create_registered_model(REGISTERED_MODEL_NAME)
            version = dest.create_model_version(
                REGISTERED_MODEL_NAME,
                source=f"models:/{new_model_id}",
                run_id=new_id,
                model_id=new_model_id,
                tags={SOURCE_TAG: origin},
            )
            print(f"Registered {REGISTERED_MODEL_NAME} version {version.version}")

    print(f"Imported run {run_id} as run {new_id} in experiment {experiment_name}")
    return new_id


def main() -> None:
    if "MLFLOW_TRACKING_URI" not in os.environ:
        sys.exit("MLFLOW_TRACKING_URI is not set, e.g. export MLFLOW_TRACKING_URI=http://127.0.0.1:5001")

    parser = argparse.ArgumentParser(description="Copy a GPU training run into the team MLflow server.")
    parser.add_argument("source", help="gs://<project_id>-training-runs/gpu-train-<run id>-<attempt> or a local copy")
    parser.add_argument("--no-register", action="store_true", help="do not add a version of the registered model")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        folder = download(args.source, Path(tmp)) if args.source.startswith("gs://") else Path(args.source)
        import_run(folder, args.source, MlflowClient(), register=not args.no_register)


if __name__ == "__main__":
    main()
