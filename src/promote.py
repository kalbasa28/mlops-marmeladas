import argparse
import os
import sys
from datetime import UTC, datetime

from mlflow import MlflowClient

from gate import gate_failures, load_gate
from train import REGISTERED_MODEL_NAME

ALIAS = "champion"


def test_metrics_of(client: MlflowClient, version: str) -> dict[str, float]:
    run = client.get_run(client.get_model_version(REGISTERED_MODEL_NAME, version).run_id)
    return {name.removeprefix("eval/"): value for name, value in run.data.metrics.items() if name.startswith("eval/")}


# A person approves every new @champion; the name and the time stay on the version
def promote(client: MlflowClient, version: str, approved_by: str) -> None:
    failures = gate_failures(test_metrics_of(client, version), load_gate())
    if failures:
        sys.exit(f"Version {version} not promoted, quality gate FAILED: " + "; ".join(failures))

    client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "approved_by", approved_by)
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME, version, "approved_at", datetime.now(UTC).isoformat(timespec="seconds")
    )
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, ALIAS, version)


def main() -> None:
    if "MLFLOW_TRACKING_URI" not in os.environ:
        sys.exit("MLFLOW_TRACKING_URI is not set, e.g. export MLFLOW_TRACKING_URI=http://127.0.0.1:5001")

    parser = argparse.ArgumentParser(description="Point @champion at a model version that passes the quality gate.")
    parser.add_argument("version")
    parser.add_argument("--approved-by", required=True, help="who approves this version for production")
    args = parser.parse_args()

    client = MlflowClient()
    promote(client, args.version, args.approved_by)
    model_version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, ALIAS)
    print(
        f"{REGISTERED_MODEL_NAME}@{ALIAS} -> version {model_version.version} "
        f"(run {model_version.run_id}), approved by {args.approved_by}"
    )


if __name__ == "__main__":
    main()
