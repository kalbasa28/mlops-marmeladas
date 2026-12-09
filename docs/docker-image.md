# Images

Three images run in the cluster. CI builds and scans the training and API images; the MLflow server image is built
on the machine that runs kind.

| Image | Dockerfile | What runs in it | Packages |
|---|---|---|---|
| Training | `docker/Dockerfile` | The Job `train`: `src/fetch_data.py` in the init container, then `prepare_data.py`, `train.py` and `evaluate.py` once | `requirements/train.txt` |
| API | `docker/api.Dockerfile` | `uvicorn api:app` on port 8000 | `requirements/api.txt` |
| MLflow server | `docker/mlflow-server.Dockerfile` | `mlflow server` with the PostgreSQL driver | `ghcr.io/mlflow/mlflow:v3.17.1` plus `psycopg2-binary` |

The training and API images:

- start from `python:3.14.6-slim-trixie` and run `apt-get upgrade` at build time;
- install the pinned packages into `/opt/venv` in a builder stage and copy only that venv into the final stage;
- run as a user with uid 1000, never as root;
- carry the commit in the label `org.opencontainers.image.revision` (`--build-arg GIT_COMMIT`).

The training image holds `params.yaml`, `src/` and `data/raw.dvc`, whose md5 becomes the run's `dvc_raw_md5` tag. It
holds no data, no model and no DVC: the init container downloads the raw files and the model goes to MLflow. The API
image holds only `src/api.py` and loads the model from MLflow at start.

The training image also runs the pipeline on the Google Cloud GPU VM (`gcp/gpu-train.sh`). It holds `nvidia-ml-py`
for that, so MLflow can log the GPU's use.

## Build

```bash
docker build -f docker/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t mlops-train:local .
docker build -f docker/api.Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t mlops-api:local .
docker build -f docker/mlflow-server.Dockerfile -t mlflow-server:3.17.1-pg docker/
```

Build from a clean working tree, so the commit in the label is the code in the image.

## Size

From the Trivy reports of CI run 48157156780 (`Metadata.Size`, commit `b9db867`); the MLflow server image from the kind
node (`status.images` of `kubectl get node`).

| Image | amd64 | arm64 |
|---|---:|---:|
| Training | 670 MB | 716 MB |
| API | 512 MB | 571 MB |
| MLflow server | 963 MB | not built |

Both CI images use `mlflow-skinny`, not the full `mlflow` with its server and UI. Until 2026-12-06 the training image
also held `dvc` and `dvc-gs`, which nothing in it ran: its venv had 144 Python packages, now it has 56, and the image
built with them on the kind node was 760 MB.

## Trivy scan

The `build` job scans both CI images on both architectures with Trivy 0.75.0. A CRITICAL finding with a fix stops the
job before anything is pushed. The full report with all severities is the artifact `trivy-<image>-<arch>`.

CI run 48157156780, 2026-12-08, with the same counts on amd64 and arm64:

| Image | CRITICAL | HIGH | MEDIUM | LOW | UNKNOWN | With a fix |
|---|---:|---:|---:|---:|---:|---:|
| Training | 0 | 47 | 66 | 72 | 12 | 2 |
| API | 0 | 47 | 66 | 72 | 12 | 2 |

The 47 HIGH findings are 11 CVEs in Debian 13.8 packages (util-linux, ncurses, systemd, libacl1, SQLite, perl-base),
none with a fixed Debian version yet. `apt-get upgrade` runs at build time, so a rebuild picks up fixes when Debian
ships them. The 2 findings with a fix are both pip 26.1.2 (CVE-2026-13346, MEDIUM, fixed in 26.2.0), one copy in the
base image and one in the venv. pip runs only at build time.

The MLflow server image is not scanned (threat T1 in [threat-model.md](threat-model.md)).

## Published images (GHCR)

Only a push to `main` publishes. The amd64 and arm64 builds are joined into one tag `sha-<first 12 characters of the
commit>`, never `latest`, and the `deploy` job pins that tag in `k8s/train-job.yaml` and `k8s/api.yaml`.

```bash
docker pull ghcr.io/kalbasa28/mlops-marmeladas:sha-<commit>
docker pull ghcr.io/kalbasa28/mlops-marmeladas-api:sha-<commit>
```
