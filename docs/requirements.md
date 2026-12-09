# Toxic Comment Detection Pipeline - Requirements v2.8

Date: 2026-12-09 | Authors: kalbasa28, lukasja111, nojusbuc

## 1. Problem

A news site's comment section gets more comments than its moderators can read. Toxic comments (insults, threats,
identity attacks, obscenity) that stay up drive readers away. The goal is a service that scores every new comment,
so moderators read the likely toxic ones first. A person still decides what is removed; the model only orders the queue.

- Data: `google/civil_comments` on Hugging Face (CC0, revision `f2970eb3a55777454c94069077cc8d9b5866312d`), comments
  from the Civil Comments platform with the share of annotators who rated each one toxic. A comment counts as toxic
  when that share is at least 0.5: 8.0% of the training, 7.9% of the validation and 8.0% of the test comments.
  After cleaning, the pipeline uses a stratified sample of 500,000 training comments and the full validation (96,255)
  and test (96,862) splits.
- Personal data: the comments are public, licensed CC0 and carry no author or user id. The service never stores or
  logs comment text (only its length and the predicted probability), and no comment text is committed to Git.
- Toxic comments are rare, so accuracy says little (a model that never flags anything scores 92%). The main quality
  metric is **F1 of the toxic class** on the test split, with **ROC AUC** as a floor on how well the model ranks
  comments. A known bias of this dataset: non-toxic comments that mention an identity ("gay", "muslim", "black", ...)
  get flagged too often, so the **false positive rate on those comments** has a ceiling.
- Scope: the U1 pipeline (reproducible training, experiment tracking) and the U2 release chain (search, registry, API,
  CI/CD with a quality gate), plus autoscaling, monitoring with alerts, drift reports, security policies and a recorded
  human approval before a model is served.
- Extended part: a self-healing loop (drift, retrain, gate, human approval, deploy), a cost analysis for Google Cloud
  (`docs/cost-analysis.md`) and a training run on a Google Cloud GPU machine started from GitHub Actions
  (`.github/workflows/gpu-train.yml`). The model itself trains on the CPU.
- Edge deployment and federated learning do not apply: comments arrive at one central server, and the data is public,
  so there is nothing to keep on users' devices.

### Stakeholders

| Stakeholder | Needs |
|-------------|-------|
| Moderators | A queue that puts toxic comments first, with few false alarms |
| Commenters | Fair treatment: a comment is not flagged for naming who the writer is |
| Site owner | Lower moderation cost; no stored personal data |
| ML team (operators) | Reproducible runs, a gate that blocks bad models, alerts before users notice a problem |

## 2. Functional requirements

| ID    | Requirement                                                                                                   | Priority |
|-------|---------------------------------------------------------------------------------------------------------------|----------|
| FR-01 | `prepare` builds the splits from the raw parquet files: label `toxicity >= 0.5`, strip and drop empty and repeated texts, keep each text in one split only, take a stratified sample of `prepare.sample_rows` training rows, and stop if the data contract (`src/contract.py`, 11 checks per split plus no shared texts) fails | Must |
| FR-02 | `train` fits TF-IDF and logistic regression in one scikit-learn pipeline with hyperparameters from `params.yaml`, picks the cut-off with the best F1 on the validation split, stores it in the model, and logs params, metrics, the cut-off and the model to MLflow | Must |
| FR-03 | `evaluate` scores the model on the held-out test split, writes `metrics.json` and logs the test metrics, the slice metrics (`fpr_identity`, `f1_short`, `f1_long`), the top tokens and the confusion matrix to the same MLflow run | Must |
| FR-04 | The whole pipeline runs with one command (`dvc repro`), and only stages whose inputs changed re-run          | Must |
| FR-05 | The MLflow Tracking Server runs in the local Kubernetes cluster and is reachable from the laptop             | Must |
| FR-06 | `python reproduce.py <run_id>` re-runs a historical MLflow run (its git commit, data version and params), compares its test metrics with the original and tags the new run `reproduces=<run_id>` | Must |
| FR-07 | Every MLflow run is tagged with the git commit (`git_commit`) and the raw data md5 (`dvc_raw_md5`) it was trained from | Must |
| FR-08 | `python src/tune.py` runs an Optuna search (`tune.n_trials` trials over `C`, `ngram_max`, `min_df`, `max_features`) scored by F1 on the validation split, logged as one MLflow parent run with one nested child run per trial, and prints the best params | Must |
| FR-09 | Every model trained by `train` is registered as a new version of `toxicity` in the MLflow Model Registry; `python src/promote.py <version> --approved-by <name>` points the alias `@champion` at a version and records who approved it and when | Must |
| FR-10 | An inference API in the cluster serves `toxicity@champion` from the registry (no model file in the image): `GET /health` returns the served model version, `POST /predict` takes 1 to 64 comments and returns, per comment, `toxic` and `probability`, plus the model version; invalid input is rejected with 422; `GET /metrics` serves Prometheus metrics | Must |
| FR-11 | A Kubernetes Job (`k8s/train-job.yaml`) runs prepare -> train -> evaluate in the cluster on CPU and logs to the cluster MLflow. Its initContainer downloads the raw files at the pinned revision and checks their sha256 (no credentials). Hyperparameters come from the ConfigMap `train-params`, the MLflow address from the ConfigMap `mlflow-config`; neither is in the Job YAML | Must |
| FR-12 | Every push to `main` and every pull request runs CI: `ruff` lint/format checks and `pytest` (data contract, metrics, gate, API contract with a fake model, registry and promotion on a throwaway SQLite registry, the self-healing loop with a stand-in retrain, the drift report on made-up comments). The images are built only if both pass | Must |
| FR-13 | CD: after lint and tests, CI downloads the pinned raw data (`src/fetch_data.py`, sha256 checked), retrains from scratch (`dvc repro --force`), runs the quality gate on `metrics.json` with the thresholds in the `gate` section of `params.yaml`, the data contract and model quality tests on the new splits and model, and an end-to-end test of the built API image serving that model. Only if all pass, and only on `main`, are the images pushed and the new `sha-<commit>` tags committed into `k8s/train-job.yaml` and `k8s/api.yaml` | Must |
| FR-14 | `promote.py` refuses to move `@champion` to a version whose test metrics (`eval/*` in its MLflow run) fail the same gate | Must |
| FR-15 | Rollback: the previous model is restored with `promote.py <version> --approved-by <name>` + API restart; the previous code and images with `git revert` (through the same CI chain) or, in an emergency, `kubectl rollout undo` | Must |
| FR-16 | Monitoring: Prometheus scrapes the API's `/metrics`; a Grafana dashboard shows request rate, p50/p95/p99 latency, share of 5xx answers, share of comments predicted toxic, comment length, predicted probability, replicas and the served version; four alerts (`ToxicityApiHighLatencyP95`, `ToxicityApiHighErrorRate`, `ToxicityPredictionShift`, `ToxicityApiDown`) link to a runbook | Must |
| FR-17 | Drift: `python src/drift.py` compares a batch of comments with the training split on text length, word count, share of capitals, predicted probability and predicted label, writes an Evidently report (HTML and JSON) and logs it to MLflow. With `MLFLOW_TRACKING_URI` set it scores with `toxicity@champion` and the run records `scored_by_version` and `scored_by_run`, otherwise with `models/model.pkl`; `simulate_drift.py` builds a shifted batch and can send it to the API | Must |
| FR-18 | Autoscaling: a HorizontalPodAutoscaler keeps 2 to 6 API replicas at 70% of the requested CPU | Must |
| FR-19 | Security: the namespace `mlops` enforces the Pod Security Standard `restricted`, so pods that could run as root, escalate privileges or keep extra capabilities are refused; a NetworkPolicy lets only MLflow reach PostgreSQL; every workload drops all Linux capabilities and forbids privilege escalation | Must |
| FR-20 | Self-healing loop: `python src/heal.py check --batch <file>` runs the drift report on a batch and, when at least half of the compared columns drifted, retrains (`dvc repro --force`), runs the quality gate and leaves the new version waiting; `python src/heal.py approve --approved-by <name>` promotes it and restarts the API. Every step is one JSON line in `reports/heal-audit.jsonl`; with `HEAL_WEBHOOK_URL` set, a blocked or failed retrain, a model below the gate, a version waiting for approval and a deploy also send a message to that address | Should |

## 3. Non-functional requirements

"Measured" values without another note come from 2026-12-06 on a 16-thread x86 CPU with a local SQLite MLflow
(training run `fdd707db`, named in `models/run_id.txt` and registered there as version 2). Values from the kind
cluster were measured on 2026-12-06 on the same machine, with images built from commit `d2c8929` (Job runs
`634a938e` and `80f254a8`).

### 3.1 Model quality and pipeline

| ID     | Category    | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|-------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-01 | Quality     | Find most toxic comments without flooding the queue | Test F1 (toxic class) >= 0.60       | `f1` in `metrics.json` / `eval/f1` in MLflow; `src/gate.py` | 0.6366 (precision 0.6128, recall 0.6622, cut-off 0.76) |
| NFR-02 | Quality     | Toxic comments rank above non-toxic ones        | Test ROC AUC >= 0.93                  | `roc_auc` in `metrics.json`; `src/gate.py`          | 0.9407 (PR AUC 0.6917) |
| NFR-25 | Fairness    | False alarms on comments that name an identity stay under a ceiling | False positive rate on non-toxic test comments that name an identity <= 0.35 | `fpr_identity` in `metrics.json`; `src/gate.py` | 0.1803 on the 3,876 non-toxic test comments that name one of 10 identity words or its plural (all non-toxic comments: 0.0363) |
| NFR-03 | Performance | Full pipeline runs on a laptop CPU              | `dvc repro --force` <= 5 min, no GPU, peak memory <= 4 GB | Stage times and peak memory of `dvc repro`      | 71 s (prepare 9 s, train 54 s, evaluate 8 s); peak 3.5 GiB in `prepare` |
| NFR-04 | Durability  | Tracking data survives a server restart         | 100% of runs and artifacts still present after deleting the MLflow pod | `kubectl delete pod`, then check the runs in the UI | MLflow pod deleted: the run, the alias with its approval tags and the model files were all still there |
| NFR-05 | Data        | The pipeline never downloads data               | 0 network calls for data inside `dvc repro`; raw data comes only from `dvc pull` or the separate `src/fetch_data.py` | Code review of `src/`: only `fetch_data.py` opens a URL, and it is not a DVC stage | 0 |

### 3.2 Experiment tracking and reproducibility

| ID     | Category        | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|-----------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-06 | Reproducibility | Any historical run can be reproduced            | `reproduce.py <run_id>` < 2 min (data already in the DVC cache) and \|delta\| <= 0.005 on every `eval/*` metric | `python reproduce.py <run_id>` prints the time, every delta and `REPRODUCED` / `MISMATCH` | `REPRODUCED` in 69 s, delta 0.0000 on all 11 `eval/*` metrics (run from a committed copy of this version) |
| NFR-07 | Traceability    | Every run points to the exact code that made it | 100% of runs have a `git_commit` tag that exists in the Git history | MLflow tags vs `git cat-file -e <commit>` | 3 of 3 training runs on the cluster (two Jobs, one retrain) carry `git_commit` `d2c89299d271`, which exists in the history |
| NFR-08 | Data version    | Every run points to the exact data that made it | 100% of runs have `dvc_raw_md5` equal to the md5 in `data/raw.dvc` at that commit | MLflow tag vs `data/raw.dvc` | 3 of 3 training runs on the cluster: `c2b5a9ba585e71e838d2f7edb870c799.dir`, same as `data/raw.dvc` |

### 3.3 Training tracking and model registry

| ID     | Category     | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|--------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-09 | Tracking     | Every training run is fully tracked             | 100% of `train` runs have params, system metrics, the training and validation datasets with their digests, `git_commit` and both seed tags, and the model with its environment | MLflow run page: Parameters, System metrics, Datasets, Tags, Artifacts | 3 of 3 training runs on the cluster: 15 params, system metrics, datasets `train` (`14b04dda`) and `val` (`0434af0a`), all tags, model |
| NFR-10 | Search cost  | The hyperparameter search stays cheap enough to repeat | `tune.py` (10 trials) <= 10 min on a laptop CPU | Duration of the `hpo-optuna-10` run in MLflow | 6 min 10 s (run `f1174f36`, 10 child runs); best trial = the committed params, validation F1 0.6355 |
| NFR-11 | Traceability | Every registry version points to the run that produced it | 100% of `toxicity` versions have a source run with a `git_commit` tag | MLflow Models page: version -> source run -> tags | 3 of 3 versions |

### 3.4 Inference

| ID     | Category     | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|--------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-12 | Latency      | Predictions are fast enough for interactive use | p95 <= 50 ms, 100 requests of one comment | `load_test.py --url http://127.0.0.1:8000` against the NodePort | One local uvicorn process: p95 2.5 ms (500 requests, 0 errors); kind cluster, 2 replicas: p95 2.8 ms (100 requests, 0 errors) |
| NFR-13 | Throughput   | One client is not slowed down by the service    | >= 50 req/s, single sequential client | `throughput_rps` from the same test                 | One local process: 451 req/s; kind cluster: 430 req/s |
| NFR-14 | Model size   | The model loads quickly at pod start            | Registered model <= 50 MB             | Size of the version's artifacts in the registry     | 22.5 MiB (`model.skops` 23,573,550 bytes); logged with each model as `model_size_mb`, 23.58 for all its files |
| NFR-15 | Image size   | The API image stays small                       | API image <= 1 GB                     | `docker image ls`                                   | 512 MB as stored on the kind node (`status.images` of `kubectl get node`); in CI run 47677660575 512 MB on amd64 and 571 MB on arm64 |
| NFR-16 | Availability | Restarting the API (new `@champion`, rollback) barely affects clients | <= 1% failed requests per `kubectl rollout restart deploy/api` | `load_test.py --requests 4000` against the NodePort while the restart runs | 0 of 4,000 failed; with 2 clients over a whole restart (20 s): 0 of 19,523 |

### 3.5 Training Job configuration

| ID     | Category       | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|----------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-17 | Configuration  | No environment config or credentials in the workload manifests | 0 URIs in `k8s/train-job.yaml` and `k8s/api.yaml`; no credentials in the cluster workloads except references to Secrets | `grep -cE "https?://" k8s/train-job.yaml k8s/api.yaml`; credentials: only `secretName` / `secretKeyRef` entries | 0 URIs in both; the Job and the API use no credentials at all (the dataset address lives in `src/fetch_data.py`, the MLflow address in `k8s/mlflow-config.yaml`) |
| NFR-18 | Traceability   | A run's params are recoverable even when they came from the ConfigMap | 100% of Job runs log every param and the tag `params_file=/etc/train-params/params.yaml` | MLflow run page: Parameters, Tags | 2 of 2 Job runs: 15 params and the tag |
| NFR-19 | Job duration   | A training Job is cheap enough to run in a defense | Job `Complete` <= 5 min on the kind cluster | `kubectl get job train -n mlops` DURATION | 94 s and 95 s (two Jobs) |

### 3.6 CI

| ID     | Category       | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|----------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-20 | Isolation      | Unit tests need no data, model or MLflow server, so they run on any fresh CI runner | 0 network calls; no DVC pull before `pytest`; tests that need the real data or model skip | The `test` job installs only pip packages and runs `pytest` | Without data or model: 51 passed, 11 skipped (CI run 48381353043, 2026-12-09) |
| NFR-21 | Feedback speed | A broken commit is reported quickly             | `lint` and `test` jobs each <= 3 min  | Job duration on the GitHub Actions run page         | `lint` 8 s, `test` 1 min 38 s (CI run 47677660575) |

### 3.7 CD and quality gate

| ID     | Category       | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|----------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-22 | Gate effectiveness | A model below the quality KPIs never gets an image or a manifest update | A gate failure skips `build`, `publish`, `deploy`: 0 images pushed, 0 manifest commits | `python src/gate.py` with `gate.min_f1: 0.70`; the `needs:` chain of the workflow | On GitHub, pull request 10 (`gate.min_f1: 0.70`), run 48377385072: `Quality gate FAILED: f1 = 0.6366232153941651 (minimum 0.7)`, exit code 1; `build`, `publish` and `deploy` were skipped (`build` runs on a green pull request). Locally the same message with f1 = 0.6365668861011055 |
| NFR-23 | Delivery time  | A good commit is ready to deploy quickly        | Push -> bot pin commit <= 20 min       | Workflow run duration                              | From the merge commit to the bot's pin commit on `main`, four merges of 2026-12-08: 7 min 0 s, 7 min 16 s, 9 min 6 s and 14 min 16 s (CI runs 48114985861, 48128954775, 48132935663, 48157156780) |
| NFR-24 | Rollback time  | A bad model is taken out of service quickly     | `promote.py <previous>` + `rollout restart` -> `/health` shows the old version in <= 2 min | Timed on the kind cluster | 24 s from the start of `promote.py` until `/health` gives only the old version; no failed call |

### 3.8 Monitoring, drift and privacy (new in v2.0)

| ID     | Category       | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|----------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-26 | Alerting       | Every alert fires when its fault happens        | Each of the 4 alerts reaches `Firing` within 5 min of causing its fault on purpose | Alertmanager UI while the fault runs | 3 of 4 on the cluster, under the KPI. `ToxicityApiDown`: 99 s after scaling the API to 0. `ToxicityPredictionShift`: 207 s after `simulate_drift.py --url` started. `ToxicityApiHighLatencyP95`: 153 s into a load on pods cut to a tenth of a CPU core. `ToxicityApiHighErrorRate`: not fired, the API gave no 5xx answer even then |
| NFR-27 | Drift          | A shifted batch of comments is reported, a normal one is not | Shifted batch: >= 3 of 5 columns drifted; plain test sample: 0 of 5 | `simulate_drift.py`, then `src/drift.py` on both batches; `tests/test_drift.py` does the same on made-up comments | Shifted (half toxic, 120 characters, capitals): 5 of 5; plain: 0 of 5. Tests pass |
| NFR-28 | Privacy        | No comment text leaves the request              | 0 comment texts in metrics, logs and drift reports | `tests/test_api.py::test_metrics_count_predictions_but_never_keep_the_text`; `tests/test_drift.py::test_a_shifted_batch_drifts` reads the saved drift report | Tests pass |

### 3.9 Scale and security (new in v2.0)

| ID     | Category       | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|----------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-29 | Scalability    | Load adds replicas, and they go away afterwards | >= 3 replicas within 3 min of sustained load; back to 2 within 5 min after it stops | `load_test.py --concurrency 8 --duration 120` against the NodePort; `kubectl get hpa -n mlops -w` | 3 replicas after 40 s of load, 6 after 43 s (116,184 requests, 0 errors); back to 2 replicas 148 s after it stopped |
| NFR-30 | Admission      | Unsafe pods never start in `mlops`              | A root pod is refused; every project workload is admitted without warnings | `kubectl run` of a root pod, then `kubectl apply` of the project manifests | 2026-12-07, fresh kind cluster: refused a plain `kubectl run` pod and a pod that sets everything else but runs as uid 0 (`runAsNonRoot != true`, `runAsUser=0`). A Deployment running as root is accepted with a warning but gets 0 pods (`FailedCreate`). Admitted without warnings: PostgreSQL, MLflow, the API and the training Job (server dry run). Not refused any more: a `:latest` image |
| NFR-31 | Network        | Only MLflow reaches the database                | A probe pod in `mlops` cannot open `postgres:5432`; MLflow still works | `nc -z -w 3` to `postgres 5432` and `mlflow 5000` from a probe pod that meets the `restricted` rules: `kubectl -n mlops run probe --rm -i --restart=Never --quiet --image=busybox:1.37 --overrides='{"spec":{"securityContext":{"runAsNonRoot":true,"runAsUser":1000,"seccompProfile":{"type":"RuntimeDefault"}},"containers":[{"name":"probe","image":"busybox:1.37","command":["sh","-c","nc -z -w 3 postgres 5432; echo postgres=$?; nc -z -w 3 mlflow 5000; echo mlflow=$?"],"securityContext":{"allowPrivilegeEscalation":false,"capabilities":{"drop":["ALL"]}}}]}}'` | 2026-12-09, probe pod as uid 1000: `postgres=1` (blocked), `mlflow=0` (open); MLflow still logs runs (the training Job of that day registered version 4) |
| NFR-32 | Vulnerabilities | No image ships with a fixable critical vulnerability | 0 fixable CRITICAL findings in both images | Trivy gate in the `build` job | 0 in both images on amd64 and arm64 (CI run 47677660575); 47 HIGH, none with a fix |

### 3.10 Extended part (new in v2.1)

| ID     | Category       | Requirement                                     | KPI                                   | How it is checked                                   | Measured |
|--------|----------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|-----------------|
| NFR-33 | Safe automation | The self-healing loop never changes what is served on its own | 0 promotions without a named approval; a retrained model below the gate never waits for approval; at most 3 retrains a day | `tests/test_heal.py` (7 tests on a throwaway registry); one full run on a plain and on a shifted batch | Tests pass. Full run with a local SQLite MLflow: plain batch `no_action`; shifted batch `pending_approval` after 73 s (retrain 68 s), `deployed` after the approval, version tagged with `incident` and `approved_by` |
| NFR-34 | Cost           | The running cost is known before any move to the cloud | Estimated monthly cost on Google Cloud at 1,000,000 comments a month <= 100 USD | `docs/cost-analysis.md`: list prices of 2026-12-06 times the requests in the manifests | 111.43 USD on GKE Autopilot with its load balancer, over the KPI; 93.56 with the API on Spot pods (estimates: the monitoring stack's share is assumed); 0.01 USD today (only the DVC bucket) |

## 4. Traceability matrix

| NFR | Test or script | CI job | Evidence |
|-----|----------------|--------|----------|
| NFR-01, NFR-02, NFR-25 | `src/gate.py`; `tests/test_gate.py`; `tests/test_model_quality.py::test_metrics_pass_the_gate` | `pipeline` | `metrics.json` artifact; `eval/*` in MLflow |
| NFR-03 | `dvc repro --force` | `pipeline` | Stage times in the job log |
| NFR-04 | `kubectl delete pod -n mlops -l app=mlflow` | | MLflow UI before and after |
| NFR-05 | Code review of `src/` | | Only `src/fetch_data.py` opens a URL |
| NFR-06 | `reproduce.py` | | Its printout (`REPRODUCED`, deltas) |
| NFR-07, NFR-08, NFR-09, NFR-11, NFR-18 | MLflow run and model pages | | Tags, params, datasets, versions |
| NFR-10 | `src/tune.py` | | Duration of the `hpo-optuna-<n>` run |
| NFR-12, NFR-13, NFR-16, NFR-29 | `load_test.py` | | JSON printout; `kubectl get hpa`; Grafana |
| NFR-14 | Registry artifacts; `model_size_mb` | | `model.skops` size; the metric in MLflow |
| NFR-15, NFR-32 | `docker image ls`; Trivy | `build` | Trivy JSON report artifact |
| NFR-17 | `grep -cE "https?://" k8s/train-job.yaml k8s/api.yaml` | | Its output |
| NFR-19 | `kubectl get job train -n mlops` | | DURATION column |
| NFR-20, NFR-21 | `pytest` | `lint`, `test` | Actions run page |
| NFR-22, NFR-23 | A red gate run on a pull request; green pushes | `pipeline`, `build`, `deploy` | Gate output; Actions run pages; GHCR tags; bot commits |
| NFR-24 | `promote.py` + `kubectl rollout restart` | | `/health` before and after |
| NFR-26 | `prometheus-rules.yaml`; the fault for each alert | | Alertmanager; Grafana |
| NFR-27 | `simulate_drift.py`; `src/drift.py`; `tests/test_drift.py` | `test` | `reports/*.html`, `*.json`; MLflow experiment `toxicity-drift`; test results |
| NFR-28 | `tests/test_api.py`; `tests/test_drift.py` | `test` | Test results |
| NFR-30, NFR-31 | `kubectl run` probes | | Refusal and timeout messages |
| NFR-33 | `tests/test_heal.py`; `src/heal.py` | `test` | Test results; `reports/heal-audit.jsonl` |
| NFR-34 | `docs/cost-analysis.md` | | Its tables and the price pages it names |
| Data contract (FR-01) | `src/contract.py`; `tests/test_data_contract.py` | `test`, `pipeline` | Test results; `prepare` stops on a failed check |
| Model behaviour (FR-02) | `tests/test_model_quality.py` | `pipeline` | Test results |
| End to end (FR-10, FR-13) | `tests/test_e2e.py` | `build` | Test results against the built API image |
| GPU runs on the team server | `src/import_gpu_run.py`; `tests/test_import_gpu_run.py` | `test` | Test results; the run in experiment `toxicity-gpu` with its `gpu_train.source` tag |

## 5. Change history

| Version | Date       | Author    | Changes                                    |
|---------|------------|-----------|--------------------------------------------|
| 1.0     | 2026-10-14 | kalbasa28 | Initial version: problem, FR-01-FR-05, NFR-01-NFR-05 |
| 1.1     | 2026-10-18 | kalbasa28 | Added FR-06 (reproduce), FR-07 (run tags), tracking/reproducibility NFR-06-NFR-08, and a "Measured" column filled from the cluster runs. |
| 1.2     | 2026-11-15 | kalbasa28 | U2 scope. Added FR-08 (hyperparameter search), FR-09 (model registry + `@champion`), NFR-09 (full training tracking), NFR-10 (search cost), NFR-11 (registry traceability). `params.yaml` switched to the search's pick (200 trees). |
| 1.3     | 2026-11-16 | kalbasa28 | Added FR-10 (inference API serving `@champion`) and inference NFR-12 (p95 latency), NFR-13 (throughput), NFR-14 (model size), NFR-15 (image size), NFR-16 (availability during restarts), all measured. |
| 1.4     | 2026-11-16 | kalbasa28 | Added FR-11 (training Job with params from ConfigMap `train-params`, MLflow address from ConfigMap `mlflow-config`), NFR-17 (no config or credentials in workload manifests), NFR-18 (params of ConfigMap runs are traceable), NFR-19 (Job duration). |
| 1.5     | 2026-11-17 | kalbasa28 | Added FR-12 (CI: lint + unit tests gate the image build), NFR-20 (unit tests isolated from data/model/MLflow), NFR-21 (CI feedback speed). |
| 1.6     | 2026-11-17 | kalbasa28 | Added FR-13 (CD chain with a quality gate from `params.yaml`), FR-14 (gate in `promote.py`), FR-15 (rollback), NFR-22 (gate effectiveness), NFR-23 (delivery time), NFR-24 (rollback time). |
| 2.0     | 2026-12-02 | lukasja111 | Team project: new problem and data (toxic comments, `google/civil_comments`), stakeholders. FR-01-FR-15 rewritten for the new pipeline (data contract, cut-off chosen on validation, slice metrics, Optuna search on the validation split, approval record on promotion, Job without credentials, data contract, model quality and end-to-end tests in CI). Added FR-16 (monitoring and alerts), FR-17 (drift), FR-18 (autoscaling), FR-19 (security policies), NFR-25 (fairness), NFR-26-NFR-28 (alerting, drift, privacy), NFR-29-NFR-32 (scaling, admission, network, vulnerabilities), and the traceability matrix. Measured values reset: the earlier ones belonged to the predictive maintenance model. |
| 2.1     | 2026-12-06 | lukasja111 | Extended part: FR-20 (self-healing loop with a human approval), NFR-33 (safe automation), NFR-34 (cost), cost analysis in `docs/cost-analysis.md`. CI also runs on pull requests; images are pushed and pinned only from `main` (FR-12, FR-13). Measured values from the kind cluster filled in; the load for NFR-29 runs 120 s. |
| 2.2     | 2026-12-06 | lukasja111 | Review pass: every measured value checked again against the cluster and a fresh retrain. CI downloads the raw data with `src/fetch_data.py` and no longer reads the bucket. The self-healing loop logs and counts a failed retrain. The data version and tracking values name the cluster runs. |
| 2.3     | 2026-12-06 | lukasja111 | Outside review: the admission policy checks each container's own `runAsNonRoot` (NFR-30); the error share counts only `/predict`, and a `promtool` unit test of all 4 alerts runs in CI (NFR-26); drift reports are scored by `@champion` (FR-17); `model_size_mb` is the size of the logged model (NFR-14); the identity slice also counts plurals and "jew", and NFR-25 is reworded to match its KPI; the load balancer and data transfer are in the cost estimate (NFR-34). |
| 2.4     | 2026-12-06 | lukasja111 | First green CI run on the team repo (47677660575, branch `dev`, commit `8f4dc3f`): NFR-15, NFR-20, NFR-21 and NFR-32 measured, NFR-23 up to the build. The end-to-end step runs pytest with `--noconftest`. |
| 2.5     | 2026-12-07 | nojusbuc | Simplifications: the namespace enforces the Pod Security Standard `restricted` instead of a CEL admission policy (FR-19, NFR-30, measured again; `:latest` images are no longer refused); the `promtool` unit test of the alert rules and its CI step are removed (NFR-26); the API has no `/livez`, its liveness probe uses `/health` (NFR-20 test count). |
| 2.6     | 2026-12-09 | lukasja111 | After the merge into `main`: NFR-23 measured on four merges; NFR-22 keeps its local red run only. GPU training on a Google Cloud Spot VM, started from GitHub Actions, with its measured cost in `docs/cost-analysis.md` (kalbasa28). The self-healing loop can send a message to `HEAL_WEBHOOK_URL` (FR-20); `tests/test_drift.py` runs the drift report in CI (NFR-27, NFR-28, NFR-20 test count); the measured values name training run `fdd707db`; the requirement files moved to `requirements/`. FR-12, FR-13 and the check of NFR-22 say what CI does today. |
| 2.7     | 2026-12-09 | kalbasa28 | GPU training runs are copied from the bucket into the team MLflow server with `src/import_gpu_run.py` (run, metric history, logged model, a new version of `toxicity`); tested in CI by `tests/test_import_gpu_run.py`. |
| 2.8     | 2026-12-09 | lukasja111 | The quality gate has a red run on GitHub (pull request 10 by nojusbuc, run 48377385072), so NFR-22 is measured there and not only locally. The README has a ports table and a table of who demos what; the runbook names an owner for every part. NFR-20 counts 51 unit tests, with the three of the GPU import. |
