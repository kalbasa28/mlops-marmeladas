# Toxic comment detection: MLOps pipeline

Repo URL: https://github.com/kalbasa28/mlops-marmeladas

Documents: [requirements](docs/requirements.md), [architecture](docs/architecture.md), [runbook](docs/runbook.md),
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

`fetch_data.py` downloads the files at the pinned dataset revision (`f2970eb3a55777454c94069077cc8d9b5866312d`) and
stops if a file's sha256 differs from the one in the script. `dvc commit` copies the files into the local DVC cache.
`reproduce.py` restores data from the cache. The last command must print `Data and pipelines are up to date.`. That
means the folder's md5 matches the pointer (`c2b5a9ba585e71e838d2f7edb870c799.dir`), so this is exactly the data the
runs were trained on.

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

The last command waits until MLflow answers and prints `OK`. The Service can lag a few seconds behind the pods. Open <http://127.0.0.1:5001> in a browser.

- `kind create cluster` switches `kubectl` to the new context `kind-mlops`. If you use several clusters:
  `kubectl config use-context kind-mlops`.
- The cluster name must be `mlops`. Docker containers reach MLflow through the node name `mlops-control-plane`.
- The MLflow server image is built locally and loaded into kind (`kind load`). It is not pulled from a registry.
- `k8s/kind-config.yaml` pins the node image (Kubernetes 1.35.0) and maps the NodePorts to `127.0.0.1`: MLflow 5001,
  API 8000, Grafana 3030, Prometheus 9090, Alertmanager 9093 (table in [Ports](#ports)).
- `k8s/namespace.yaml` turns on Kubernetes' built-in Pod Security Standard `restricted` for the namespace `mlops`:
  pods that could run as root, escalate privileges or keep extra Linux capabilities are refused. `k8s/policy/` holds
  a NetworkPolicy that lets only MLflow reach PostgreSQL. `k8s/metrics-server` installs the metrics server the
  autoscaler reads CPU from.
- `k8s/mlflow-config.yaml` is the ConfigMap `mlflow-config` with the in-cluster MLflow address (`http://mlflow:5000`) and
  experiment name. The training Job and the inference API read it with `envFrom`; neither manifest contains the URI.
- The PostgreSQL password is random and exists only in the Secret, never in Git. To read it:
  `kubectl get secret postgres-credentials -n mlops -o jsonpath='{.data.password}' | base64 -d`.
- Runs survive pod restarts: the database and artifacts live on PersistentVolumeClaims (NFR-04). Test it with
  `kubectl delete pod -n mlops -l app=mlflow`: after the new pod is ready, all runs are still in the UI.

## 4. Configure MLflow access

```bash
cp .env.example .env
set -a && source .env && set +a
```

`.env` sets `MLFLOW_TRACKING_URI=http://127.0.0.1:5001` and `MLFLOW_EXPERIMENT_NAME=toxicity`.
It is gitignored. Load it in every new terminal. `train.py` exits with an error if `MLFLOW_TRACKING_URI` is not set,
so runs never land in a local `./mlruns` folder by mistake.

## 5. Run the pipeline

```bash
dvc repro
```

| Stage | Reads | Writes |
|---|---|---|
| `prepare` | raw parquet files, `params.yaml: prepare` | `data/processed/train.parquet`, `val.parquet`, `test.parquet`: label `toxicity >= 0.5`, strip and drop empty and repeated texts, a text stays in one split only, a stratified sample of `prepare.sample_rows` training rows; stops if the data contract (`src/contract.py`) fails |
| `train` | `train.parquet`, `val.parquet`, `params.yaml: train` | `models/model.pkl`, `models/run_id.txt`; TF-IDF and logistic regression in one scikit-learn pipeline, the cut-off chosen on the validation split by F1 and stored in the model; MLflow run with params, `train/*` metrics, the cut-off, model, tags `git_commit` and `dvc_raw_md5`; a new version of the registered model `toxicity` |
| `evaluate` | model, `test.parquet` | `metrics.json`; `eval/*` test metrics in the same MLflow run, including the slices `fpr_identity` (false positive rate on non-toxic comments that mention an identity), `f1_short` and `f1_long` |

The full pipeline takes about 75 seconds on a 16-thread CPU; `prepare` needs up to 3.5 GB of memory.

## 6. See the results

- MLflow UI: <http://127.0.0.1:5001> → experiment `toxicity`. Each run has its params (`train.C`, …),
  `train/*` and `eval/*` metrics, the cut-off (`threshold`), the model (skops format), the top tokens and the confusion
  matrix (`eval/` artifacts), and tags `git_commit` and `dvc_raw_md5`.
- Terminal: `dvc metrics show` (current test metrics), `dvc params diff` and `dvc metrics diff` (compared with the last commit).

## 7. Change a parameter and re-run

```bash
# edit params.yaml, e.g. train.C: 1.05 -> 2.0
dvc status        # shows that the params of stage train changed
dvc repro         # prepare is skipped; only train and evaluate re-run
dvc metrics diff  # compare with the committed metrics
git add params.yaml dvc.lock metrics.json models/run_id.txt
git commit -m "run: C 2.0"
dvc push          # only with write access to the DVC remote
```

DVC re-runs a stage only when the hash of one of its deps, params or outs changed. `prepare` depends only on
`params.yaml: prepare`, so changing a `train.*` parameter never re-samples the data. Changing `prepare.sample_rows`
re-runs all three stages.

Commit code changes in `src/` **before** `dvc repro`. The run's `git_commit` tag is the HEAD at training time,
and `reproduce.py` checks out that commit.

## 8. Reproduce a historical run

```bash
python reproduce.py <mlflow_run_id>
```

This needs a clean working tree: commit the outputs of your last `dvc repro` first, as in section 7.
The script reads the run from MLflow, checks out its `git_commit`, restores the raw data
for that commit from the DVC cache, rebuilds `params.yaml` from the run's logged params, runs `dvc repro --force`, and
compares every `eval/*` metric (tolerance 0.005). Then it switches back to your branch. It prints `REPRODUCED` or `MISMATCH`, and
it tags the new run `reproduces=<original run id>` (FR-06, NFR-06).

Run ids come from the MLflow UI or `models/run_id.txt`. On a fresh cluster, reproduce one of your own runs.

## 9. Training image (Docker)

The image runs the three stages once and logs the run to the cluster MLflow. It contains no data and no model: the raw
parquet files are mounted read-only at run time.

```bash
IMAGE=$(grep -m1 -o 'ghcr.io/kalbasa28/mlops-marmeladas:sha-[0-9a-f]*' k8s/train-job.yaml)   # the tag CI pinned last
docker pull "$IMAGE"

docker run --rm --network kind \
  -e MLFLOW_TRACKING_URI=http://mlops-control-plane:30500 \
  -e MLFLOW_EXPERIMENT_NAME=toxicity \
  -v "$PWD/data/raw:/app/data/raw:ro" \
  "$IMAGE"
```

The GitHub Actions workflow (`.github/workflows/ci-cd.yml`) builds this image and the API image on every push to `main`,
natively for amd64 and arm64. It smoke-tests them, scans them with Trivy (a fixable CRITICAL blocks the push) and pushes
them as `sha-<commit>`. Never `latest`. Before any of that it runs lint, unit tests, the pipeline and the quality gate
(section 13). Run the lint and test checks locally:

```bash
pip install -r requirements.txt -r requirements/api.txt -r requirements/dev.txt
ruff check . && ruff format --check .   # `ruff format .` fixes formatting
pytest
```

Most tests need no data, model or MLflow server: the API tests swap in a fake model and the registry tests use a
throwaway SQLite registry. The data contract and model quality tests also check the real splits and model once
`dvc repro` has run, and the end-to-end tests call a running API when `API_URL` is set (section 12). To build locally
instead:

```bash
docker build -f docker/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t mlops-train:local .
```

Size and the Trivy scan results: [`docs/docker-image.md`](docs/docker-image.md).

## 10. DVC remote on Google Cloud Storage (Terraform)

The DVC remote is a GCS bucket defined as code in `terraform/gcs/`: the Cloud Storage and IAM APIs, one bucket
(`<project_id>-dvc`, region `europe-central2`, private, uniform bucket-level access) and a service account `dvc-reader`
that may only read objects in this bucket (CI does not use it: it downloads the data from Hugging Face). To create your own copy you need
a GCP project with billing enabled.

```bash
gcloud auth login
gcloud config set project <your-project-id>
gcloud auth application-default login

cd terraform/gcs
# set project_id in terraform.tfvars to <your-project-id>
terraform init
terraform plan -out=tfplan   # review: 24 resources to add (6 for the DVC remote, 18 for GPU training, below)
terraform apply tfplan
cd ../..

dvc remote modify --local gcs url "$(terraform -chdir=terraform/gcs output -raw dvc_remote_url)"
dvc push
```

- Terraform and DVC both use the Application Default Credentials from `gcloud auth application-default login`;
  there is no key file. When the login page lists permissions, tick all of them.
- `dvc remote modify --local` writes your bucket URL to `.dvc/config.local` (gitignored), so the committed
  config keeps pointing at the original bucket.
- Terraform state lives in the GCS bucket `mlops-marmeladas-tfstate` (object versioning on), set in the `backend "gcs"`
  block of `versions.tf`, so every project member shares it. That bucket is not managed by this config. For your own
  project, create a bucket with `gcloud storage buckets create gs://<name> --uniform-bucket-level-access` and
  `gcloud storage buckets update gs://<name> --versioning`, put its name in `versions.tf`, then `terraform init`.
- The bucket has `force_destroy = false`, so `terraform destroy` refuses to delete it while it holds data.

### GPU training on a spot T4 (GitHub Actions)

The same Terraform config (`terraform/gcs/gpu.tf`) sets up training on a GCP GPU, started from GitHub with no key
stored anywhere:

- an instance template `gpu-train`: `n1-standard-4` with one NVIDIA T4, Container-Optimized OS, spot, deleted on
  preemption and after at most 2 hours;
- a service account `gpu-trainer` for the VM: it may read and write the bucket `<project_id>-training-runs`, write logs and
  delete instances named `gpu-train-*`, nothing else;
- Workload Identity Federation for this repository and a service account `gpu-launcher` that the workflow becomes: it
  may create instances, run them as `gpu-trainer` and read the runs bucket.

The project needs GPU quota: "GPUs (all regions)" of at least 1 (IAM & Admin > Quotas). After `terraform apply`,
store the workflow's settings as repository variables (not secrets, none of them is a credential):

```bash
terraform -chdir=terraform/gcs output -json gpu_workflow_variables \
  | python -c "import json, sys; [print(k, v) for k, v in json.load(sys.stdin).items()]" \
  | while read -r name value; do gh variable set "$name" --body "$value"; done
```

Run it with **Actions > GPU training (GCP) > Run workflow** or `gh workflow run gpu-train.yml`. The workflow starts the
VM in the first zone with a free spot T4 and waits. The VM (`gcp/gpu-train.sh`) installs the GPU driver, starts a
throwaway MLflow server, runs `fetch_data.py`, prepare, train and evaluate in the training image with the GPU attached,
uploads everything to `gs://<project_id>-training-runs/gpu-train-<run id>-<attempt>/` and deletes itself, also when a step
fails. The job summary shows `metrics.json`, and the run's MLflow record includes GPU usage (`system/gpu_*`). The VM's
output is in Cloud Logging while it runs.

To bring a run into the team MLflow server in the cluster:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
python src/import_gpu_run.py gs://<project_id>-training-runs/gpu-train-<run id>-<attempt>
```

`src/import_gpu_run.py` downloads the folder and recreates the run in the experiment `toxicity-gpu`: params, tags, the
full metric history (with `system/gpu_*`), datasets, `eval/*` artifacts, the VM's `train.log`, `nvidia-smi.txt` and
`metrics.json` under `gpu_vm/`, and the logged model. It registers the model as a new version of `toxicity`, tagged
`gpu_train.source`, but does not move `@champion`. Promote it with `src/promote.py <version>` like any other version.
Running it again for the same folder does nothing (the run is found by its `gpu_train.source_run_id` tag). If an import
broke halfway, delete the half-made run in the MLflow UI first: it carries the tag and counts as imported.

## 11. Training as a Kubernetes Job

`k8s/train-job.yaml` runs the published training image inside the cluster. One pod, two containers, the same image:

| Container | Does | Sees |
|---|---|---|
| `fetch-data` (initContainer) | `python src/fetch_data.py`: downloads the raw parquet files from Hugging Face at the pinned revision, checks their sha256, writes them to a shared `emptyDir` | the internet; no credentials |
| `train` | prepare → train → evaluate, logs the run to `http://mlflow:5000` | the raw files as a read-only folder; no cloud credentials |

The image tag is pinned in the manifest (`sha-<commit>`), so the tag decides the code and the data version (the dataset
revision and the sha256 of every file are in `src/fetch_data.py`, baked into the image; they are the same bytes as
`data/raw.dvc`). The hyperparameters come from the ConfigMap `train-params`, mounted at
`/etc/train-params/params.yaml` and passed to the scripts with `PARAMS_FILE`. The MLflow address comes from the
ConfigMap `mlflow-config` (section 3). The container may use up to 5 GiB of memory, because `prepare` reads the whole
training split.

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

The new run appears in the MLflow UI with `git_commit` = the commit the image was built from and the tag
`params_file=/etc/train-params/params.yaml`. With the committed params, its test metrics are identical to a `dvc repro`
outside the cluster. Like every training run, it registers a new version of `toxicity`; `@champion` does not move.

To try other hyperparameters without a new image, change them in the ConfigMap and run the Job again:

```bash
kubectl edit configmap train-params -n mlops       # e.g. train.C: 1.05 -> 0.5
kubectl delete job train -n mlops --ignore-not-found
kubectl apply -f k8s/train-job.yaml
```

The run's params in MLflow are what was actually used. They can differ from `params.yaml` at the run's `git_commit`;
the tag `params_file` shows the run read them from the ConfigMap. `reproduce.py` rebuilds params from the MLflow run,
so such runs are still reproducible. Recreate the ConfigMap from `params.yaml` (command above) to go back.

- A Job runs once. To run it again: `kubectl delete job train -n mlops`, then `kubectl apply` again. Finished Jobs
  are deleted automatically after 24 h (`ttlSecondsAfterFinished`).
- To train a new image: push to `main` and wait for CI. Its `deploy` job commits the new `sha-<commit>` tag into
  `k8s/train-job.yaml` (section 13); `git pull`, then run the Job again.

## 12. Inference API

`src/api.py` (FastAPI) serves the model that the alias `toxicity@champion` points to in the cluster MLflow
registry. At startup it resolves the alias to a fixed version, loads it and keeps it in memory. The image contains no
model file.

Needs section 3 (cluster with MLflow) and at least one registered model version with the alias. Every `dvc repro` registers
a new version; point the alias at one:

```bash
python src/promote.py <version> --approved-by <your name>     # e.g. 1 on a fresh cluster; versions are listed in the MLflow UI under Models
```

`promote.py` records the approval on the version (tags `approved_by` and `approved_at`).

Deploy (2 to 6 replicas behind the NodePort Service `api`; the HorizontalPodAutoscaler in `k8s/hpa.yaml` sets the
count from CPU use). The image `ghcr.io/kalbasa28/mlops-marmeladas-api:sha-<commit>` is built by CI, and CI pins its
tag in `k8s/api.yaml` (section 13), so `git pull` first:

```bash
kubectl apply -f k8s/api.yaml -f k8s/hpa.yaml
kubectl -n mlops rollout status deploy/api
```

Call it from the host (the kind config maps the NodePort to `127.0.0.1:8000`):

```bash
curl 127.0.0.1:8000/health
curl -X POST 127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '[{"text": "You are a stupid idiot."}, {"text": "Thank you, this article was very helpful."}]'
```

`/health` returns the served model version. `/predict` takes 1 to 64 comments of 1 to 10,000 characters and returns
`model_version` and, per comment, `toxic` and `probability`; anything else is a 422. `/metrics` serves the Prometheus
metrics; no comment text is stored or exported. Interactive docs: <http://127.0.0.1:8000/docs>.

- **New model:** move the alias (`python src/promote.py <version> --approved-by <your name>`), then
  `kubectl -n mlops rollout restart deploy/api`.
  Running pods keep the version they loaded at startup until they are replaced. Rollback is the same with the older version.
  `promote.py` refuses a version whose test metrics are below the `gate` section of `params.yaml` (section 13).
- The restart replaces one pod at a time and stops an old pod only after the new one has loaded its model
  (`maxUnavailable: 0`, readiness probe on `/health`, `preStop` sleep), so clients see at most a few failed requests (NFR-16).
- Load test (100 requests, p95): `python load_test.py --url http://127.0.0.1:8000`. With `--concurrency 8
  --duration 120` it keeps several clients busy, enough for the autoscaler to add pods.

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
| `pipeline` | `python src/fetch_data.py` (the raw parquet files from Hugging Face at the pinned revision, sha256 checked), `dvc repro --force` against a throwaway MLflow (`sqlite:///ci-mlflow.db` on the runner), `python src/gate.py`, the data contract and model quality tests on the new splits and model, then the model is exported as an artifact | test F1 or ROC AUC in `metrics.json` is below `gate.min_f1` / `gate.min_roc_auc` in `params.yaml`, or `fpr_identity` is above `gate.max_fpr_identity`; a data contract or model behaviour test fails |
| `build`, `publish` | training and API images, amd64 + arm64, smoke test, end-to-end test (the API image serves the exported model, `tests/test_e2e.py` calls it over HTTP), Trivy, push as `sha-<commit>` | a failed smoke or end-to-end test, or a fixable CRITICAL vulnerability |
| `deploy` | `github-actions[bot]` commits the new `sha-<commit>` tags into `k8s/train-job.yaml` and `k8s/api.yaml` | |

The model trained in CI only decides whether the commit may ship; it is thrown away with the runner. The model that is
served comes from the cluster: the Job trains the same commit with the same data and seed, which gives the same metrics
(`reproduce.py` measured a difference of 0.0000). `promote.py` checks the gate again on that version's metrics before it
moves `@champion`, so a model trained outside CI (for example with params changed only in the ConfigMap) cannot reach the API
if it is below the gate.

The first run creates the GHCR package `mlops-marmeladas-api`. It inherits the visibility of the public repository, so the kind node
pulls it without credentials (if it is private, make it public in the package settings on GitHub).

**Deploy** after a green run (the bot commit is on `main`):

```bash
git pull --no-rebase
kubectl create configmap train-params -n mlops --from-file=params.yaml --dry-run=client -o yaml | kubectl apply -f -
kubectl delete job train -n mlops --ignore-not-found
kubectl apply -f k8s/train-job.yaml
kubectl wait -n mlops --for=condition=complete job/train --timeout=600s
python src/promote.py <new version> --approved-by <your name>   # the version the Job registered (MLflow UI, Models)
kubectl apply -f k8s/api.yaml                # new image tag -> rolling update, the new pods load the new @champion
kubectl -n mlops rollout status deploy/api
curl 127.0.0.1:8000/health                   # shows the new version
```

If `kubectl apply` prints `deployment.apps/api unchanged` (same image, only the alias moved), restart instead:
`kubectl -n mlops rollout restart deploy/api`.

**Red run** (a model below the gate does not pass): set `gate.min_f1: 0.70` in `params.yaml` on a branch, push it and
open a pull request (CI retrains itself, a local `dvc repro` is not needed). The `pipeline` job fails at the quality
gate (test F1 0.6366 < 0.70). `build`, `publish` and `deploy` are skipped, so no image is pushed and the manifests on
`main` still point at the last good images. Close the pull request afterwards. Pull request 10 is such a run:
[run 48377385072](https://github.com/kalbasa28/mlops-marmeladas/actions/runs/48377385072).

**Rollback:**

- Model: `python src/promote.py <previous version> --approved-by <your name>` (it must pass the gate too), then
  `kubectl -n mlops rollout restart deploy/api`.
- Code (images): `git revert <bad commit>` and push. CI runs the whole chain on the old code, including the gate, and the
  bot pins the rebuilt images; then deploy as above. Reverting only the bot's pin commit does not help: that push runs CI
  too, which rebuilds the same code and pins it again.
- Emergency, without waiting for CI: `kubectl -n mlops rollout undo deploy/api` returns the API to its previous image at
  once. The cluster then differs from `main` until the next deploy.

## 14. Hyperparameter search and model registry

```bash
dvc repro prepare           # tune.py reads data/processed/train.parquet and val.parquet
python src/tune.py          # Optuna search, logged as one parent run with a child run per trial
```

`tune.py` runs `tune.n_trials` Optuna trials over `C`, `ngram_max`, `min_df` and `max_features` (ranges in
`params.yaml: tune`). Each trial fits on the training split, picks its cut-off on the validation split and is scored by
validation F1, so the test split stays untouched. The first trial is the current `params.yaml: train`. The best
parameters are printed. In MLflow, open the run `hpo-optuna-<n>` to see the child runs.

To use the result, copy the printed values into `params.yaml: train` and run the pipeline (section 7). Every `train`
run registers its model as a new version of `toxicity` in the MLflow registry (Models tab).
The API serves the version with the alias `@champion`:

```bash
python src/promote.py <version> --approved-by <your name>     # checks the quality gate, records the approval, moves @champion
kubectl -n mlops rollout restart deploy/api
```

## 15. Self-healing loop

`src/heal.py` checks a batch of comments for drift, retrains when it drifted and runs the quality gate. It never
deploys on its own: a person approves the new version in a second step.

Build a shifted batch and check it:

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

## Ports

| Address | Service | Used for |
|---|---|---|
| `127.0.0.1:5001` | MLflow | UI, tracking and registry (`MLFLOW_TRACKING_URI`) |
| `127.0.0.1:8000` | Inference API | `/predict`, `/health`, `/metrics`, `/docs` |
| `127.0.0.1:3030` | Grafana | dashboard "Toxicity API" |
| `127.0.0.1:9090` | Prometheus | `/alerts` |
| `127.0.0.1:9093` | Alertmanager | firing alerts |

The NodePort behind each address: [docs/architecture.md](docs/architecture.md#ports).

## Who demos what

| Part of the defense | What is shown | Who |
|---|---|---|
| Problem and requirements | the problem and two measured NFRs in `docs/requirements.md` | Nojus (nojusbuc) |
| Architecture | the diagram in `docs/architecture.md` | Nojus (nojusbuc) |
| Live path: data and MLflow | `dvc repro`, the run in MLflow, `promote.py` moving `@champion` | Lukas (lukasja111) |
| Live path: CI/CD | a green run, the red gate run, rollback | Lukas (lukasja111) |
| Live path: `/predict` and dashboard | `/predict` in the cluster, the load test and the autoscaler, Grafana, an alert | Lukas (lukasja111) |
| Live path: drift | `simulate_drift.py`, the Evidently report, `src/heal.py` | Lukas (lukasja111) |
| Governance artefact | `docs/model-card.md` and one traceability row | Rokas (kalbasa28) |
| GPU training on Google Cloud | the workflow run and the imported run in MLflow | Rokas (kalbasa28) |

Questions and the live edit: each of us answers for their own part and edits one file of another member.

## Stop and clean up

```bash
kind delete cluster --name mlops
```

This deletes the cluster, including all MLflow runs and artifacts. Quitting Docker Desktop instead only pauses it:
after a restart the cluster, PostgreSQL and MLflow come back with all runs.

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
