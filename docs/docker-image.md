# Images

Three images run in the cluster. CI builds and scans the training and API images; the MLflow server image is built
on the machine that runs kind.

| Image | Dockerfile | What runs in it | Packages |
|---|---|---|---|
| Training | `docker/Dockerfile` | The Job `train`: `src/fetch_data.py` in the init container, then `prepare_data.py`, `train.py` and `evaluate.py` once | `requirements-train.txt` |
| API | `docker/api.Dockerfile` | `uvicorn api:app` on port 8000 | `requirements-api.txt` |
| MLflow server | `docker/mlflow-server.Dockerfile` | `mlflow server` with the PostgreSQL driver | `ghcr.io/mlflow/mlflow:v3.17.1` plus `psycopg2-binary` |

The training and API images:

- start from `python:3.14.6-slim-trixie` and run `apt-get upgrade` at build time;
- install the pinned packages into `/opt/venv` in a builder stage and copy only that venv into the final stage;
- run as a user with uid 1000, never as root;
- carry the commit in the label `org.opencontainers.image.revision` (`--build-arg GIT_COMMIT`).

The training image holds `params.yaml`, `src/` and `data/raw.dvc`, whose md5 becomes the run's `dvc_raw_md5` tag. It
holds no data, no model and no DVC: the init container downloads the raw files and the model goes to MLflow. The API
image holds only `src/api.py` and loads the model from MLflow at start.

## Build

```bash
docker build -f docker/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t mlops-train:local .
docker build -f docker/api.Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t mlops-api:local .
docker build -f docker/mlflow-server.Dockerfile -t mlflow-server:3.17.1-pg docker/
```

Build from a clean working tree, so the commit in the label is the code in the image.

## Size

| Image | Size | Where it was measured |
|---|---:|---|
| Training | *CI run* | `Metadata.Size` in the Trivy report of the `build` job |
| API | 512 MB | On the kind node (`status.images` of `kubectl get node`) |
| MLflow server | 963 MB | On the kind node |

Both CI images use `mlflow-skinny`, not the full `mlflow` with its server and UI. Until 2026-12-06 the training image
also held `dvc` and `dvc-gs`, which nothing in it ran: its venv had 144 Python packages, now it has 55.

## Trivy scan

The `build` job scans both CI images on both architectures with Trivy 0.75.0. A CRITICAL finding with a fix stops the
job before anything is pushed. The full report with all severities is the artifact `trivy-<image>-<arch>`.

| Image | CRITICAL | HIGH | MEDIUM | LOW | With a fix |
|---|---:|---:|---:|---:|---:|
| Training | *CI run* | | | | |
| API | *CI run* | | | | |

The MLflow server image is not scanned (threat T1 in [threat-model.md](threat-model.md)).

## Published images (GHCR)

Only a push to `main` publishes. The amd64 and arm64 builds are joined into one tag `sha-<first 12 characters of the
commit>`, never `latest`, and the `deploy` job pins that tag in `k8s/train-job.yaml` and `k8s/api.yaml`.

```bash
docker pull ghcr.io/kalbasa28/mlops-marmeladas:sha-<commit>
docker pull ghcr.io/kalbasa28/mlops-marmeladas-api:sha-<commit>
```
