import os
import sys

import mlflow

RUN_ID_FILE = "models/run_id.txt"


# Last run's model as a folder
def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python src/export_model.py <folder>")
    if "MLFLOW_TRACKING_URI" not in os.environ:
        sys.exit("MLFLOW_TRACKING_URI is not set, e.g. export MLFLOW_TRACKING_URI=http://127.0.0.1:5001")

    with open(RUN_ID_FILE) as f:
        run = mlflow.get_run(f.read().strip())
    model_id = run.outputs.model_outputs[0].model_id
    print(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{model_id}", dst_path=sys.argv[1]))


if __name__ == "__main__":
    main()
