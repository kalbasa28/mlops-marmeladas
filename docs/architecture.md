# Architecture

One system: comments go in at `/predict`, a model from the registry answers, and everything that changes the model
(data, code, parameters, approval) leaves a record. The diagram shows what runs in the demo.

```mermaid
flowchart LR
    client([Client]) -->|"POST /predict :8000"| apisvc

    subgraph host["Developer machine"]
        dvc["DVC pipeline<br/>prepare, train, evaluate"]
        tools["promote.py, heal.py<br/>drift.py, reproduce.py"]
    end

    subgraph github["GitHub"]
        ci["CI/CD workflow<br/>lint, test, pipeline and gate,<br/>build, end-to-end, Trivy"]
        ghcr[("GHCR<br/>train and API images")]
        ci --> ghcr
    end

    hf[("Hugging Face<br/>civil_comments, pinned revision")]
    gcs[("Cloud Storage<br/>DVC remote")]

    subgraph kind["kind cluster mlops"]
        subgraph ns["namespace mlops: Pod Security restricted, NetworkPolicy"]
            apisvc["Service api<br/>NodePort 30800"] --> api["API pods<br/>2 to 6 replicas"]
            hpa[HPA] -.->|scales| api
            job["Job train<br/>fetch-data, then the pipeline"]
            mlflow["MLflow<br/>tracking and registry"]
            pg[("PostgreSQL")]
            api -->|"loads toxicity@champion at start"| mlflow
            job -->|"run, model version"| mlflow
            mlflow --> pg
        end
        subgraph mon["namespace monitoring"]
            prom[Prometheus] --> am[Alertmanager]
            graf[Grafana] --> prom
        end
        ms[metrics-server] -.-> hpa
        prom -->|"scrapes /metrics"| api
    end

    hf --> job
    dvc -->|"dvc push, dvc pull"| gcs
    hf --> ci
    ghcr --> job
    ghcr --> api
    dvc -->|"runs, models :5001"| mlflow
    tools -->|"alias, approval, drift reports"| mlflow
    dvc -->|"git push"| ci
```

## Components

| Component | Where it is defined | What it does |
|-----------|---------------------|--------------|
| Data | `data/raw.dvc`, `src/fetch_data.py` | Four parquet files of `google/civil_comments` at a pinned revision, tracked by DVC, with the sha256 of every file in the code |
| Pipeline | `dvc.yaml`, `src/prepare_data.py`, `src/train.py`, `src/evaluate.py` | Builds the splits and checks the data contract, trains TF-IDF with logistic regression, picks the cut-off on validation, writes test metrics |
| Tracking and registry | `k8s/mlflow.yaml`, `k8s/postgres.yaml` | MLflow with PostgreSQL and two volumes. Every run has its commit, data version and params; every model is a version of `toxicity`; the alias `@champion` marks what is served |
| Quality gate | `src/gate.py`, `params.yaml: gate` | Stops CI and `promote.py` when F1 or ROC AUC is too low or the false positive rate on identity mentions is too high |
| Approval | `src/promote.py` | Moves `@champion` only with `--approved-by`; the name and the time stay on the version |
| Training Job | `k8s/train-job.yaml`, `docker/Dockerfile` | Trains inside the cluster from a pinned image; downloads the data itself, needs no credentials |
| GPU training | `.github/workflows/gpu-train.yml`, `gcp/gpu-train.sh`, `terraform/gcs/gpu.tf` | Runs the same pipeline in the training image on a Google Cloud Spot VM with a T4, started by hand from GitHub Actions with no stored key; the results go to a bucket and the VM deletes itself; `src/import_gpu_run.py` copies a run from the bucket into the cluster MLflow and registers its model. Not in the diagram: it is no part of the demo cluster |
| Inference API | `src/api.py`, `k8s/api.yaml`, `docker/api.Dockerfile` | FastAPI; loads the champion from the registry at start; `/predict`, `/health`, `/metrics`; keeps no comment text |
| Autoscaling | `k8s/hpa.yaml`, `k8s/metrics-server/` | 2 to 6 API replicas at 70% of the requested CPU |
| Monitoring | `k8s/monitoring/` | Prometheus scrapes the API, Grafana shows the dashboard, four alerts go to Alertmanager and link to `docs/runbook.md` |
| Drift | `src/drift.py`, `simulate_drift.py` | Evidently report of a batch against the training data, scored by `@champion`, logged to MLflow |
| Self-healing loop | `src/heal.py` | Drift, retrain, gate, then a stop until a person approves; `approve` moves `@champion` and restarts the API. Every step is a line in `reports/heal-audit.jsonl`; with `HEAL_WEBHOOK_URL` set the main ones also go to the team chat |
| Security | `k8s/namespace.yaml`, `k8s/policy/`, the `securityContext` of every workload | Non-root pods, only MLflow reaches PostgreSQL, Secrets created by hand and never in Git, Trivy in CI |
| CI/CD | `.github/workflows/ci-cd.yml` | Lint, tests, retrain and gate, image build, end-to-end test, Trivy, publish, pin of the new tags in `k8s/` |

## Ports

| Address on the machine that runs kind | Service | NodePort |
|---------------------------------------|---------|----------|
| `127.0.0.1:5001` | MLflow UI and API | 30500 |
| `127.0.0.1:8000` | Inference API | 30800 |
| `127.0.0.1:3030` | Grafana | 30300 |
| `127.0.0.1:9090` | Prometheus | 30900 |
| `127.0.0.1:9093` | Alertmanager | 30903 |

PostgreSQL has no port outside the cluster.

## How a model reaches production

1. A commit on `main` starts CI. The pipeline downloads the pinned data, retrains, and the gate decides whether the
   commit may ship. Only then are the images built, tested end to end, scanned and published, and their tags pinned
   in `k8s/` by a bot commit.
2. The Job trains the same commit inside the cluster and registers a new version of `toxicity`.
3. A person runs `promote.py <version> --approved-by <name>`. The gate is checked again on that version's metrics.
4. The API pods are restarted one by one and load the new champion. `/health` shows the version.

Rollback is step 3 with the previous version, then the restart.

## Why it is built this way

- The model is not in the image. The API asks the registry for `@champion`, so a model change needs no new image and a
  rollback is one alias move.
- The cut-off lives inside the model. Training picks it on validation, so the API, the evaluation and the drift report
  all use the same one.
- The Job downloads its data from the public source and checks sha256, so the cluster holds no cloud key.
- The API never stores or logs a comment. Monitoring and drift use only lengths, probabilities and labels.
- The pod rules are Kubernetes' own Pod Security Standard `restricted`, turned on with two labels on the namespace:
  nothing extra to install or write.
