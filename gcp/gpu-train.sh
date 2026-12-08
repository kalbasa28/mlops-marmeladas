#!/bin/bash
# Startup script of a GPU training VM (Container-Optimized OS + 1 T4), passed in by .github/workflows/gpu-train.yml.
# Installs the GPU driver, starts a throwaway MLflow server, runs prepare -> train -> evaluate in the training image
# with the GPU attached, uploads everything to the runs bucket and deletes the VM, also when a step fails.
set -uo pipefail

metadata() { curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/$1"; }
NAME=$(metadata instance/name)
ZONE=$(metadata instance/zone | awk -F/ '{print $NF}')
TRAIN_IMAGE=$(metadata instance/attributes/train-image)
RESULTS=$(metadata instance/attributes/results)

MLFLOW_IMAGE=ghcr.io/mlflow/mlflow:v3.17.1
GCLOUD_IMAGE=gcr.io/google.com/cloudsdktool/google-cloud-cli:591.0.0-slim
OUT=/mnt/stateful_partition/out
mkdir -p "$OUT" && chmod 777 "$OUT"

gcloud() { docker run --rm --network host -v "$OUT:/out" "$GCLOUD_IMAGE" gcloud "$@"; }

# Upload and delete on any exit, so a failed run never keeps a GPU billed
finish() {
  set +e
  echo "$1" > "$OUT/status"
  docker stop mlflow > /dev/null 2>&1
  gcloud storage cp --recursive '/out/*' "$RESULTS/"
  gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet
}
trap 'finish $?' EXIT
set -e

echo "== $NAME in $ZONE: $TRAIN_IMAGE -> $RESULTS"

cos-extensions install gpu
mount --bind /var/lib/nvidia /var/lib/nvidia
mount -o remount,exec /var/lib/nvidia
/var/lib/nvidia/bin/nvidia-smi | tee "$OUT/nvidia-smi.txt"

# Run-local MLflow: the team server lives in the kind cluster and is not reachable from GCP
docker run -d --name mlflow --network host -v "$OUT:/out" "$MLFLOW_IMAGE" \
  mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:////out/mlflow.db --artifacts-destination /out/artifacts
for _ in $(seq 60); do curl -sf http://127.0.0.1:5000/health > /dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:5000/health > /dev/null

# The driver's libraries and devices, as Container-Optimized OS documents for GPU containers
docker run --rm --network host \
  --volume /var/lib/nvidia/lib64:/usr/local/nvidia/lib64 \
  --volume /var/lib/nvidia/bin:/usr/local/nvidia/bin \
  --device /dev/nvidia0 --device /dev/nvidia-uvm --device /dev/nvidiactl \
  -e LD_LIBRARY_PATH=/usr/local/nvidia/lib64 \
  -e MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
  -e MLFLOW_EXPERIMENT_NAME=toxicity-gpu \
  -v "$OUT:/out" \
  "$TRAIN_IMAGE" \
  sh -c 'python src/fetch_data.py && python src/prepare_data.py && python src/train.py && python src/evaluate.py && cp metrics.json models/run_id.txt /out/' \
  2>&1 | tee "$OUT/train.log"
