# Toxic comment detection: MLOps pipeline

Repo URL: https://github.com/kalbasa28/mlops-marmeladas

Documents: [report](report.pdf), [requirements](docs/requirements.md), [architecture](docs/architecture.md), [runbook](docs/runbook.md),
[threat model](docs/threat-model.md), [model card](docs/model-card.md), [images](docs/docker-image.md), [inference API](docs/inference-api.md),
[cost analysis](docs/cost-analysis.md).

On Windows, use the PowerShell versions of the commands in [docs/windows.md](docs/windows.md).

Lookups: [ports](#ports), [who demos what](#who-demos-what).

## How to run it

## 1. Clone and create the Python environment

```bash
git clone https://github.com/kalbasa28/mlops-marmeladas.git
cd mlops-marmeladas
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Activate the venv (`source .venv/bin/activate`) in every new terminal before running `dvc` or `python`.

With Nix, run `nix-shell` first: `shell.nix` brings Python 3.14, kind, kubectl, Helm, Trivy, the GitHub CLI and actionlint.

## 2. Get the raw data

The pipeline never downloads data itself (NFR-05). Put the four parquet files of the Hugging Face dataset
`google/civil_comments` into `data/raw/` once, in one of two ways.

**Option A: from the DVC remote on Google Cloud Storage** (needs read access to the bucket):

```bash
gcloud auth application-default login
dvc pull data/raw.dvc
```

The bucket `gs://mlops-marmeladas-dvc` is private. Ask the GCP project owner for access for your Google account
(project members with `roles/editor` can read and write it), or use option B.

**Option B: from Hugging Face** (any machine):

```bash
python src/fetch_data.py
dvc commit --force data/raw.dvc
dvc status data/raw.dvc
```

`fetch_data.py` downloads the files at the pinned dataset revision and stops if a file's sha256 differs. The last
command must print `Data and pipelines are up to date.`.

To use your own bucket instead, see section 10.

## 3. Create the cluster and start MLflow

```bash
kind create cluster --name mlops --config k8s/kind-config.yaml

docker build -f docker/mlflow-server.Dockerfile -t mlflow-server:3.17.1-pg docker/
kind load docker-image mlflow-server:3.17.1-pg --name mlops

kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/policy/
kubectl apply -k k8s/metrics-server
kubectl apply -f k8s/mlflow-config.yaml
kubectl create secret generic postgres-credentials -n mlops \
  --from-literal=username=mlflow \
  --from-literal=password="$(openssl rand -hex 16)"
kubectl apply -f k8s/postgres.yaml
kubectl apply -f k8s/mlflow.yaml

kubectl wait -n mlops --for=condition=Available deployment/postgres deployment/mlflow --timeout=180s
until curl -sf http://127.0.0.1:5001/health; do sleep 2; done; echo
```

The last command waits until MLflow answers and prints `OK`. Open <http://127.0.0.1:5001> in a browser.

- `kind create cluster` switches `kubectl` to the new context `kind-mlops`. If you use several clusters:
  `kubectl config use-context kind-mlops`.
- The cluster name must be `mlops`. Docker containers reach MLflow through the node name `mlops-control-plane`.
- The PostgreSQL password is random and exists only in the Secret, never in Git. To read it:
  `kubectl get secret postgres-credentials -n mlops -o jsonpath='{.data.password}' | base64 -d`.

## 4. Configure MLflow access

```bash
cp .env.example .env
set -a && source .env && set +a
```

`.env` sets `MLFLOW_TRACKING_URI=http://127.0.0.1:5001` and `MLFLOW_EXPERIMENT_NAME=toxicity`. It is gitignored. Load
it in every new terminal.

## 5. Run the pipeline

```bash
dvc repro
```

| Stage | Reads | Writes |
|---|---|---|
| `prepare` | raw parquet files, `params.yaml: prepare` | `data/processed/train.parquet`, `val.parquet`, `test.parquet`; stops if the data contract (`src/contract.py`) fails |
| `train` | `train.parquet`, `val.parquet`, `params.yaml: train` | `models/model.pkl`, `models/run_id.txt`; an MLflow run; a new version of the registered model `toxicity` |
| `evaluate` | model, `test.parquet` | `metrics.json`; `eval/*` test metrics in the same MLflow run |

`prepare` needs up to 3.5 GB of memory.

## 6. See the results

- MLflow UI: <http://127.0.0.1:5001>, experiment `toxicity`.
- Terminal: `dvc metrics show` (current test metrics), `dvc params diff` and `dvc metrics diff` (compared with the last commit).

## 7. Change a parameter and re-run

Edit `params.yaml`, for example `train.C: 1.05` to `2.0`, then:

```bash
dvc status
dvc repro
dvc metrics diff
git add params.yaml dvc.lock metrics.json models/run_id.txt
git commit -m "run: C 2.0"
dvc push
```

`dvc status` shows that the params of stage `train` changed, and `dvc repro` skips `prepare`. `dvc metrics diff`
compares with the committed metrics. `dvc push` needs write access to the DVC remote.

Commit code changes in `src/` **before** `dvc repro`. The run's `git_commit` tag is the HEAD at training time,
and `reproduce.py` checks out that commit.

## 8. Reproduce a historical run

```bash
python reproduce.py <mlflow_run_id>
```

This needs a clean working tree: commit the outputs of your last `dvc repro` first, as in section 7. The script
re-runs the pipeline at the run's commit, data and params, compares every `eval/*` metric and prints `REPRODUCED` or
`MISMATCH`.

Run ids come from the MLflow UI or `models/run_id.txt`.

## 9. Training image (Docker)

The image runs the three stages once and logs the run to the cluster MLflow. It contains no data and no model: the raw
parquet files are mounted read-only at run time.

```bash
IMAGE=$(grep -m1 -o 'ghcr.io/kalbasa28/mlops-marmeladas:sha-[0-9a-f]*' k8s/train-job.yaml)
docker pull "$IMAGE"

docker run --rm --network kind \
  -e MLFLOW_TRACKING_URI=http://mlops-control-plane:30500 \
  -e MLFLOW_EXPERIMENT_NAME=toxicity \
  -v "$PWD/data/raw:/app/data/raw:ro" \
  "$IMAGE"
```

`IMAGE` is the tag CI pinned last. CI builds this image and the API image on every push to `main` and pushes them as
`sha-<commit>` (section 13). Run the lint and test checks locally:

```bash
pip install -r requirements.txt -r requirements/api.txt -r requirements/dev.txt
ruff check . && ruff format --check .
pytest
```

`ruff format .` fixes formatting. Most tests need no data, model or MLflow server; the end-to-end tests call a running
API when `API_URL` is set (section 12). To build the image locally:

```bash
docker build -f docker/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t mlops-train:local .
```

Size and the Trivy scan results: [`docs/docker-image.md`](docs/docker-image.md).

## 10. DVC remote on Google Cloud Storage (Terraform)

The DVC remote is a GCS bucket defined as code in `terraform/gcs/`, with a service account `dvc-reader` that may only
read it. To create your own copy you need a GCP project with billing enabled. Set `project_id` in
`terraform/gcs/terraform.tfvars` to your project id first.

```bash
gcloud auth login
gcloud config set project <your-project-id>
gcloud auth application-default login

cd terraform/gcs
terraform init
terraform plan -out=tfplan
terraform apply tfplan
cd ../..

dvc remote modify --local gcs url "$(terraform -chdir=terraform/gcs output -raw dvc_remote_url)"
dvc push
```

- `terraform plan` should show 24 resources to add: 6 for the DVC remote, 18 for GPU training (below).
- Terraform and DVC both use the Application Default Credentials from `gcloud auth application-default login`;
  there is no key file. When the login page lists permissions, tick all of them.
- `dvc remote modify --local` writes your bucket URL to `.dvc/config.local` (gitignored), so the committed
  config keeps pointing at the original bucket.
- Terraform state lives in the GCS bucket `mlops-marmeladas-tfstate`, set in `versions.tf`. For your own project,
  create a bucket with `gcloud storage buckets create gs://<name> --uniform-bucket-level-access` and
  `gcloud storage buckets update gs://<name> --versioning`, put its name in `versions.tf`, then `terraform init`.
- The bucket has `force_destroy = false`, so `terraform destroy` refuses to delete it while it holds data.

### GPU training on a spot T4 (GitHub Actions)

The same Terraform config (`terraform/gcs/gpu.tf`) sets up training on a GCP GPU, started from GitHub with no key
stored anywhere (Workload Identity Federation). Details: [`docs/threat-model.md`](docs/threat-model.md) and
[`docs/cost-analysis.md`](docs/cost-analysis.md).

The project needs GPU quota: "GPUs (all regions)" of at least 1 (IAM & Admin > Quotas). After `terraform apply`,
store the workflow's settings as repository variables (not secrets, none of them is a credential):

```bash
terraform -chdir=terraform/gcs output -json gpu_workflow_variables \
  | python -c "import json, sys; [print(k, v) for k, v in json.load(sys.stdin).items()]" \
  | while read -r name value; do gh variable set "$name" --body "$value"; done
```

Run it with **Actions > GPU training (GCP) > Run workflow** or `gh workflow run gpu-train.yml`. The VM trains with the
GPU attached, uploads everything to `gs://<project_id>-training-runs/gpu-train-<run id>-<attempt>/` and deletes
itself, also when a step fails. The job summary shows `metrics.json`.

To bring a run into the team MLflow server in the cluster:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
python src/import_gpu_run.py gs://<project_id>-training-runs/gpu-train-<run id>-<attempt>
```

`src/import_gpu_run.py` recreates the run in the experiment `toxicity-gpu` and registers the model as a new version of
`toxicity`. It does not move `@champion`. Running it again for the same folder does nothing. If an import broke
halfway, delete the half-made run in the MLflow UI first.

## 11. Training as a Kubernetes Job

`k8s/train-job.yaml` runs the published training image inside the cluster: an initContainer downloads the raw files
from Hugging Face, then the pipeline runs and logs to the cluster MLflow. The hyperparameters come from the ConfigMap
`train-params`.

Needs section 3 first (cluster with MLflow). Create the params ConfigMap from `params.yaml` (the same command updates it after you edit `params.yaml`):

```bash
kubectl create configmap train-params -n mlops --from-file=params.yaml --dry-run=client -o yaml | kubectl apply -f -
```

Run the Job and follow it:

```bash
kubectl apply -f k8s/train-job.yaml
kubectl wait -n mlops --for=condition=complete job/train --timeout=600s
kubectl logs -n mlops job/train -c fetch-data
kubectl logs -n mlops job/train -c train
```

The new run appears in the MLflow UI. Like every training run, it registers a new version of `toxicity`; `@champion`
does not move.

To try other hyperparameters without a new image, change them in the ConfigMap and run the Job again:

```bash
kubectl edit configmap train-params -n mlops
kubectl delete job train -n mlops --ignore-not-found
kubectl apply -f k8s/train-job.yaml
```

In the editor, change for example `train.C: 1.05` to `0.5`. Recreate the ConfigMap from `params.yaml` (command above)
to go back.

- A Job runs once. To run it again: `kubectl delete job train -n mlops`, then `kubectl apply` again. Finished Jobs
  are deleted automatically after 24 h (`ttlSecondsAfterFinished`).
- To train a new image: push to `main` and wait for CI. Its `deploy` job commits the new `sha-<commit>` tag into
  `k8s/train-job.yaml` (section 13); `git pull`, then run the Job again.

## 12. Inference API

`src/api.py` (FastAPI) serves the model that the alias `toxicity@champion` points to in the cluster MLflow
registry. The image contains no model file.

Needs section 3 (cluster with MLflow) and at least one registered model version with the alias. Every `dvc repro` registers
a new version; point the alias at one:

```bash
python src/promote.py <version> --approved-by <your name>
```

On a fresh cluster the version is 1; versions are listed in the MLflow UI under Models. `promote.py` records the
approval on the version (tags `approved_by` and `approved_at`).

Deploy the API with its autoscaler (2 to 6 replicas). CI pins the image tag in `k8s/api.yaml` (section 13), so
`git pull` first:

```bash
kubectl apply -f k8s/api.yaml -f k8s/hpa.yaml
kubectl -n mlops rollout status deploy/api
```

Call it from the host:

```bash
curl 127.0.0.1:8000/health
curl -X POST 127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '[{"text": "You are a stupid idiot."}, {"text": "Thank you, this article was very helpful."}]'
```

`/health` returns the served model version. `/predict` takes 1 to 64 comments and returns `toxic` and `probability`
for each. Interactive docs: <http://127.0.0.1:8000/docs>.

- **New model:** move the alias (`python src/promote.py <version> --approved-by <your name>`), then
  `kubectl -n mlops rollout restart deploy/api`. Rollback is the same with the older version.
- Load test: `python load_test.py --url http://127.0.0.1:8000`. With `--concurrency 8 --duration 120` the autoscaler
  adds pods.

Endpoints, load test results (p95, throughput), the restart test and model size: [`docs/inference-api.md`](docs/inference-api.md).

### Monitoring: Prometheus, Grafana, alerts

Prometheus, Grafana and Alertmanager come from the Helm chart `kube-prometheus-stack`, installed into the namespace
`monitoring` with the settings in `k8s/monitoring/values.yaml`. Needs [Helm](https://helm.sh) (`brew install helm`)
and the API from above.

```bash
kubectl create namespace monitoring
kubectl create secret generic grafana-admin -n monitoring \
  --from-literal=admin-user=admin \
  --from-literal=admin-password="$(openssl rand -hex 16)"
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm install prometheus prometheus-community/kube-prometheus-stack --version 94.5.0 \
  -n monitoring -f k8s/monitoring/values.yaml --wait --timeout 10m
kubectl apply -k k8s/monitoring
```

- The release must be called `prometheus`: Prometheus only picks up rules and scrape targets with the label
  `release: prometheus`.
- `kubectl apply -k k8s/monitoring` adds the scrape target for the API (`servicemonitor.yaml`), the four alerts
  (`prometheus-rules.yaml`) and the Grafana dashboard "Toxicity API" (`dashboard.json`).
- Grafana: <http://127.0.0.1:3030>, user `admin`, password:
  `kubectl -n monitoring get secret grafana-admin -o jsonpath='{.data.admin-password}' | base64 -d`.
  Prometheus: <http://127.0.0.1:9090/alerts>. Alertmanager: <http://127.0.0.1:9093>.
- What each alert means and how to fire it on purpose: [`docs/runbook.md`](docs/runbook.md).

## 13. CI/CD: quality gate, deploy, rollback

Every push to `main` and every pull request runs `.github/workflows/ci-cd.yml`. A pull request stops after `build`:
images are pushed and pinned only from `main`.

| Job | What it does | Stops the chain when |
|---|---|---|
| `lint`, `test` | `ruff check`, `ruff format --check`, `pytest` | a lint error, an unformatted file, a failing test |
| `pipeline` | `python src/fetch_data.py`, `dvc repro --force` against a throwaway MLflow, `python src/gate.py`, the data contract and model quality tests | a metric in `metrics.json` misses the `gate` section of `params.yaml`; a data contract or model quality test fails |
| `build`, `publish` | training and API images for amd64 and arm64, smoke test, end-to-end test, Trivy, push as `sha-<commit>` | a failed smoke or end-to-end test, or a fixable CRITICAL vulnerability |
| `deploy` | `github-actions[bot]` commits the new `sha-<commit>` tags into `k8s/train-job.yaml` and `k8s/api.yaml` | |

The model trained in CI only decides whether the commit may ship. The served model is trained by the Job in the
cluster, and `promote.py` checks the gate again before it moves `@champion`.

**Deploy** after a green run (the bot commit is on `main`):

```bash
git pull --no-rebase
kubectl create configmap train-params -n mlops --from-file=params.yaml --dry-run=client -o yaml | kubectl apply -f -
kubectl delete job train -n mlops --ignore-not-found
kubectl apply -f k8s/train-job.yaml
kubectl wait -n mlops --for=condition=complete job/train --timeout=600s
python src/promote.py <new version> --approved-by <your name>
kubectl apply -f k8s/api.yaml
kubectl -n mlops rollout status deploy/api
curl 127.0.0.1:8000/health
```

`<new version>` is the version the Job registered (MLflow UI, Models). `/health` shows the new version.

If `kubectl apply` prints `deployment.apps/api unchanged` (same image, only the alias moved), restart instead:
`kubectl -n mlops rollout restart deploy/api`.

**Red run** (a model below the gate does not pass): set `gate.min_f1: 0.70` in `params.yaml` on a branch, push it and
open a pull request. The `pipeline` job fails at the quality gate, and `build`, `publish` and `deploy` are skipped.
Close the pull request afterwards. Pull request 10 is such a run:
[run 48377385072](https://github.com/kalbasa28/mlops-marmeladas/actions/runs/48377385072).

**Rollback:**

- Model: `python src/promote.py <previous version> --approved-by <your name>` (it must pass the gate too), then
  `kubectl -n mlops rollout restart deploy/api`.
- Code (images): `git revert <bad commit>` and push, wait for CI, then deploy as above. Reverting only the bot's pin
  commit does not help: that push rebuilds the same code and pins it again.
- Emergency, without waiting for CI: `kubectl -n mlops rollout undo deploy/api` returns the API to its previous image at
  once. The cluster then differs from `main` until the next deploy.

## 14. Hyperparameter search and model registry

```bash
dvc repro prepare
python src/tune.py
```

`tune.py` runs `tune.n_trials` Optuna trials (ranges in `params.yaml: tune`), scored by validation F1, and prints the
best parameters. In MLflow, open the run `hpo-optuna-<n>` to see the child runs.

To use the result, copy the printed values into `params.yaml: train` and run the pipeline (section 7). The API serves
the version with the alias `@champion`:

```bash
python src/promote.py <version> --approved-by <your name>
kubectl -n mlops rollout restart deploy/api
```

`promote.py` checks the quality gate, records the approval and moves `@champion`.

## 15. Self-healing loop

`src/heal.py` checks a batch of comments for drift, retrains when it drifted and runs the quality gate. It never
deploys on its own. Someone approves the new version in a second step.

This is how we build a batch and check it.

```bash
python simulate_drift.py
python src/heal.py check --batch reports/batch.parquet
```

| It ends with | Meaning |
|---|---|
| `no_action` | fewer than half of the compared columns drifted |
| `blocked` | 3 retrains were already started today |
| `retrain_failed` | the retraining itself failed; the attempt still counts |
| `gate_failed` | the retrained model is below the gate, `@champion` is untouched |
| `pending_approval` | the new version is registered and waits for a person |

Approve the waiting version:

```bash
python src/heal.py approve --approved-by <your name>
```

This checks the gate again, records the approval, moves `@champion` and restarts the API. Every step is one JSON line
in `reports/heal-audit.jsonl`. With `HEAL_WEBHOOK_URL` set to a chat webhook address, the loop also sends a message
when a retrain is blocked or fails, when the retrained model is below the gate, when a version waits for approval and
when it is deployed.

The retraining is a normal `dvc repro --force`, so the working tree must be committed before it, as in section 7. It
reads `data/raw`, not the batch, so on unchanged data the new version has the same metrics. Afterwards commit
`dvc.lock`, `metrics.json` and `models/run_id.txt`, so the repository names the new run.

## Stop and clean up

```bash
kind delete cluster --name mlops
```

This deletes the cluster, including all MLflow runs and artifacts. Quitting Docker Desktop instead only pauses it:
after a restart the cluster, PostgreSQL and MLflow come back with all runs.

## Ports

More detailed info at [docs/architecture.md](docs/architecture.md#ports).

| Address | Service | Used for |
|---|---|---|
| `127.0.0.1:5001` | MLflow | UI, tracking and registry (`MLFLOW_TRACKING_URI`) |
| `127.0.0.1:8000` | Inference API | `/predict`, `/health`, `/metrics`, `/docs` |
| `127.0.0.1:3030` | Grafana | dashboard "Toxicity API" |
| `127.0.0.1:9090` | Prometheus | `/alerts` |
| `127.0.0.1:9093` | Alertmanager | firing alerts |

## Who demos what

| Item | What is shown | Who |
|---|---|---|
| Problem and requirements | the problem and two measured NFRs in `docs/requirements.md` | Nojus (nojusbuc) |
| Architecture | the diagram in `docs/architecture.md` | Nojus (nojusbuc) |
| Live path: data and MLflow | `dvc repro`, the run in MLflow, `promote.py` moving `@champion` | Lukas (lukasja111) |
| Live path: CI/CD | a green run, the red gate run, rollback | Lukas (lukasja111) |
| Live path: `/predict` and dashboard | `/predict` in the cluster, the load test and the autoscaler, Grafana, an alert | Lukas (lukasja111) |
| Live path: drift | `simulate_drift.py`, the Evidently report, `src/heal.py` | Lukas (lukasja111) |
| Governance artefact | `docs/model-card.md` and one traceability row | Rokas (kalbasa28) |
| GPU training on Google Cloud | the workflow run and the imported run in MLflow | Rokas (kalbasa28) |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `train.py`: `MLFLOW_TRACKING_URI is not set` | Run `set -a && source .env && set +a` in this terminal |
| `403 Invalid Host header` | MLflow accepts only the host names listed in `--allowed-hosts` (`k8s/mlflow.yaml`). Use `127.0.0.1:5001` from the host, `mlops-control-plane:30500` from Docker |
| `curl 127.0.0.1:5001` refuses the connection | The cluster was created without `k8s/kind-config.yaml` (port mappings are fixed at creation: delete and recreate the cluster), or the MLflow pod is not ready (`kubectl get pods -n mlops`) |
| `python: command not found` during `dvc repro` | The venv is not active: `source .venv/bin/activate` |
| `dvc pull`/`push`: `CERTIFICATE_VERIFY_FAILED` | The python.org installer on macOS ships without root certificates. Run `/Applications/Python 3.14/Install Certificates.command` once |
| `dvc pull`/`push`: `403` or `401` from `storage.googleapis.com` | No access to the bucket, or no credentials: run `gcloud auth application-default login`; ask the owner for access or use your own bucket (section 10) |
| `dvc pull`/`push` prints `I... fork_posix.cc` lines | Harmless log lines from Google's gRPC library |
| `fetch-data` log: `checksum mismatch` or a connection error | Hugging Face served other bytes or could not be reached: check <https://huggingface.co/datasets/google/civil_comments>, then delete and re-apply the Job |
| API pod not ready, log: `Model load failed (n/30): Registered model alias champion not found` | No version has the alias yet: `python src/promote.py <version> --approved-by <your name>`; the pod retries for about 2.5 minutes, then restarts |
| API or Job pod `ImagePullBackOff` | The pinned tag is not on GHCR yet (wait for the `deploy` job, then `git pull`), or the GHCR package is private: make it public in the package settings on GitHub |
| Pod stuck in `CreateContainerConfigError` or `ContainerCreating`, event `configmap "mlflow-config" not found` (or `"train-params"`) | Create the ConfigMap: `kubectl apply -f k8s/mlflow-config.yaml` (section 3) / the `train-params` command in section 11 |
