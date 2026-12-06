import sys

import mlflow

RUN_ID_FILE = "models/run_id.txt"


# The model of the last training run as a plain folder: the CI end-to-end test serves it without a registry
def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python src/export_model.py <folder>")

    with open(RUN_ID_FILE) as f:
        run = mlflow.get_run(f.read().strip())
    model_id = run.outputs.model_outputs[0].model_id
    print(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{model_id}", dst_path=sys.argv[1]))


if __name__ == "__main__":
    main()
