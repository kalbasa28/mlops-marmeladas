# Inference API

`src/api.py` is a FastAPI service that serves the model registered as `toxicity@champion` in the cluster MLflow. At startup it resolves the alias to a version number, loads that version from the registry, and keeps it in memory. The image (`docker/api.Dockerfile`) contains only `api.py`: no model file. A new `@champion` goes live only after `kubectl -n mlops rollout restart deploy/api`.

With `MODEL_URI` set to a folder instead of a `models:/` address, it serves an exported model without a registry. The CI end-to-end test runs the API image this way (README section 13).

## Endpoints

| Method | Path       | Response |
|--------|------------|----------|
| GET    | `/health`  | `{"status": "ok", "model_version": "1"}` (readiness probe) |
| GET    | `/livez`   | `{"status": "alive"}` (liveness probe) |
| GET    | `/metrics` | Prometheus metrics, see below |
| POST   | `/predict` | `{"model_version": "1", "predictions": [{"toxic": true, "probability": 1.0}, {"toxic": false, "probability": 0.0268}]}` |

Request body for `/predict`: a list of 1 to 64 comments, each with a `text` of 1 to 10,000 characters. Anything else, including an empty list, returns 422.

```json
[{"text": "You are a stupid idiot."}, {"text": "Thank you, this article was very helpful."}]
```

A comment is `toxic` when its probability reaches the cut-off stored in the model. Training picks the cut-off on the validation split (0.76 with the committed params), and the API reads it from the loaded model, so the label always matches the served version.

### Metrics

| Metric | Type | Labels |
|--------|------|--------|
| `toxicity_api_requests_total` | counter | `endpoint`, `status` |
| `toxicity_api_request_duration_seconds` | histogram | `endpoint` |
| `toxicity_predictions_total` | counter | `label` (`toxic` or `ok`) |
| `toxicity_text_length_chars` | histogram | |
| `toxicity_probability` | histogram | |
| `toxicity_model_info` | gauge, always 1 | `version` |

Only lengths and probabilities are recorded. The comment text is never stored, logged or exported.

## Build, deploy, call

The image is built and pushed to GHCR by CI (`ghcr.io/kalbasa28/mlops-marmeladas-api:sha-<commit>`), which also pins its tag in `k8s/api.yaml` (README section 13).

```bash
kubectl apply -f k8s/api.yaml -f k8s/hpa.yaml
kubectl -n mlops rollout status deploy/api
curl 127.0.0.1:8000/health
```

Without a cluster, export the model of the last training run and serve the folder:

```bash
pip install -r requirements-api.txt
python src/export_model.py /tmp/model
MODEL_URI=/tmp/model uvicorn --app-dir src api:app --port 8000
```

## Load test

`load_test.py` sends 10 warm-up requests (not measured), then `POST /predict` requests with one comment each, taken from the first 500 rows of `data/processed/test.parquet`, and prints p50/p95/p99/max latency, errors and throughput. `--requests` sets the count (default 100), `--concurrency` the number of clients sending at the same time, and `--duration` sends for that many seconds instead of a fixed count. Each client keeps its connection for 100 requests and then opens a new one, so pods added by the autoscaler get traffic too.

```bash
python load_test.py --url http://127.0.0.1:8000 --requests 500
python load_test.py --url http://127.0.0.1:8000 --concurrency 4 --duration 10
```

The NodePort reaches every API pod through the Service, so the load test runs from the host and needs no pod of its own.

### Results

Measured 2026-12-02 on a 16-thread x86 CPU: one uvicorn process outside the cluster serving the exported version 1, 0 errors in both runs.

| Run | Requests | p50 (ms) | **p95 (ms)** | p99 (ms) | max (ms) | Throughput (req/s) |
|-----|----------|----------|--------------|----------|----------|--------------------|
| 1 client | 500 | 2.2 | **2.5** | 3.1 | 3.6 | 450.9 |
| 4 clients, 10 s | 3,960 | 10.1 | **13.8** | 15.7 | 18.6 | 395.8 |

- One uvicorn process runs the model on about one CPU core (Python's global interpreter lock), so four clients wait for each other: latency rises and throughput stays about the same. More replicas raise the throughput, which is what the autoscaler adds.

Measured 2026-12-06 on the kind cluster on the same machine, through the NodePort, version 1, 0 errors in every run:

| Run | Replicas | Requests | p50 (ms) | **p95 (ms)** | p99 (ms) | max (ms) | Throughput (req/s) |
|-----|----------|----------|----------|--------------|----------|----------|--------------------|
| 1 client | 2 | 100 | 2.3 | **2.8** | 3.2 | 3.3 | 430.2 |
| 2 clients | 2 | 2,000 | 2.8 | **5.8** | 6.6 | 59.2 | 557.8 |
| 8 clients, 120 s | 2 to 6 | 116,184 | 6.7 | **19.2** | 23.0 | 135.3 | 968.1 |

- In the 120 s run the autoscaler had 3 replicas ready after 40 s and 6 after 43 s (CPU at 329% of the request against a target of 70%). 148 s after the load stopped the Deployment was back at 2 replicas.
- The six pods counted 116,194 answers with status 200 on `/predict`: the 116,184 measured requests and the 10 warm-up ones.
- An earlier version of `load_test.py` opened a new connection for every request. In a 120 s run with 8 clients 4,058 of 75,457 requests then failed before they reached the API (the pods counted no failed request): the host ran out of free ports. Since the script reuses connections that no longer happens.

### Before/after: one model call instead of two

The first version called `predict()` for the label and `predict_proba()` for the probability, so every comment went through the TF-IDF vectorizer twice. `predict()` of the trained pipeline compares the probability with the stored cut-off, so `probability >= cut-off` gives the same label with one call (checked: identical labels on 300 comments).

| Version | Time per comment (ms) |
|---------|-----------------------|
| `predict` + `predict_proba` | 2.15 |
| `predict_proba` only        | 0.90 |

Measured on the model itself, without HTTP, on the same CPU.

## Model size

Version 1 as stored in the registry: `model.skops` is 23,573,550 bytes (22.5 MiB). The rest is MLflow metadata (`MLmodel`, environment files, input example).

## Restarts (deploying a new `@champion`, rollback)

A new model goes live with `kubectl -n mlops rollout restart deploy/api`. To measure what clients see during that, run the load test against the NodePort while the restart runs:

```bash
python load_test.py --url http://127.0.0.1:8000 --requests 4000 &
sleep 3 && kubectl -n mlops rollout restart deploy/api && wait
```

Measured 2026-12-06 on the kind cluster:

| Load | Failed requests | max (ms) |
|------|-----------------|----------|
| 1 client, 4,000 requests | 0 / 4,000 | 6.0 |
| 2 clients for 40 s, the whole restart (20 s) inside | 0 / 19,523 | 58.8 |

Measured on the earlier predictive maintenance API, with the same rollout settings (`maxSurge: 1`, `maxUnavailable: 0`, `preStop` sleep):

| `k8s/api.yaml` | Restarts | Failed requests |
|----------------|----------|-----------------|
| 2 replicas, no `preStop` | 1 | 73 / 4,000 (1.8%) |
| 2 replicas, `preStop: sleep 5 s` | 8 | 14 / 32,000 overall; per restart 13, 0, 1, 0, 0, 0, 0, 0 |

Why the `preStop` hook: when a pod is deleted, Kubernetes sends it SIGTERM and removes it from the Service's endpoints at the same time. Until every node has applied the endpoint change, new connections can still be routed to the pod that is shutting down, and they fail. The 5-second sleep keeps the old pod serving while the endpoint removal spreads; only then does uvicorn get SIGTERM. A rare failed request can still happen (one restart had 13); clients that need zero failures should retry.
