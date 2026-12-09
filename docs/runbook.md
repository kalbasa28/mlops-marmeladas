# Runbook

What to do when an alert fires or a part of the system breaks. The commands were run on the kind cluster on
2026-12-06, and the times come from those runs.

## Where to look

| What | Address |
|------|---------|
| API | <http://127.0.0.1:8000/health> |
| Grafana, dashboard "Toxicity API" | <http://127.0.0.1:3030> |
| Prometheus, firing and pending alerts | <http://127.0.0.1:9090/alerts> |
| Alertmanager | <http://127.0.0.1:9093> |
| MLflow | <http://127.0.0.1:5001> |

Grafana user `admin`, password:

```bash
kubectl -n monitoring get secret grafana-admin -o jsonpath='{.data.admin-password}' | base64 -d
```

First look, whatever the alert:

```bash
kubectl -n mlops get pods,hpa
curl 127.0.0.1:8000/health
kubectl -n mlops logs deploy/api --tail=50
```

## Alerts

The rules are in `k8s/monitoring/prometheus-rules.yaml`. Each section below says how the alert was tested.

| Alert | Fires when | Severity |
|-------|------------|----------|
| `ToxicityApiHighLatencyP95` | p95 of `/predict` is above 50 ms for 2 minutes | warning |
| `ToxicityApiHighErrorRate` | more than 1% of the `/predict` requests get a 5xx answer for 2 minutes | critical |
| `ToxicityPredictionShift` | the share of comments predicted toxic is above 20% or below 2% for 2 minutes, while more than 1 comment a second arrives | warning |
| `ToxicityApiDown` | no API pod answers the metrics scrape for 1 minute | critical |

### ToxicityApiHighLatencyP95

**Symptom.** Panel "Latency of /predict": the p95 line is above 50 ms. Clients wait longer, nothing fails yet.

**Diagnosis.**

```bash
kubectl -n mlops get hpa api
kubectl top pods -n mlops
kubectl -n mlops get deploy api -o jsonpath='{.spec.template.spec.containers[0].resources}'
kubectl -n mlops rollout history deploy/api
```

- 6 replicas and CPU still far above 70%: more load than six pods carry. Panel "Requests per second" shows the burst.
- A CPU limit below `1`: the Deployment was changed.
- A new revision or a new model version shortly before the alert: that change is the suspect.

**Mitigation.**

- Load: the autoscaler adds pods on its own (6 pods 43 s into the test load). Nothing to do by hand.
- A changed Deployment: `kubectl -n mlops rollout undo deploy/api`. In the test the normal limits were back after 31 s.
- A new model: roll it back, see [Rollback](#rollback).

**Escalation.** Still firing after the mitigation: the owner of the API and the cluster.

**How it was tested.** Normal load cannot cause it: one request takes 3.5 ms, the largest allowed one (64 comments of
10,000 characters) 33 ms. With the pods cut to a tenth of a CPU core the alert fired 153 s into the load, p95 0.46 s:

```bash
kubectl -n mlops set resources deploy/api -c api --requests=cpu=100m --limits=cpu=100m
python load_test.py --url http://127.0.0.1:8000 --concurrency 8 --duration 280
kubectl -n mlops rollout undo deploy/api
```

### ToxicityApiHighErrorRate

**Symptom.** Panel "Share of 5xx answers" is above 1%. Clients get errors instead of predictions.

**Diagnosis.**

```bash
kubectl -n mlops logs deploy/api --tail=100
kubectl -n mlops get pods -l app=api
kubectl -n mlops rollout history deploy/api
curl 127.0.0.1:8000/health
```

- A traceback in the log names the failing code.
- A new revision in the history: a new image went out.
- A new `model_version` in `/health`: a new model went out.

**Mitigation.**

- A new image: `kubectl -n mlops rollout undo deploy/api`.
- A new model: roll it back, see [Rollback](#rollback).

**Escalation.** At once, it is critical: the owner of the API. If the model is the cause, the owner of the model too.

**How it was tested.** It was not fired on the cluster. The API gave no 5xx answer in any test, also not with the
pods cut to a tenth of a CPU core. It reads the same recording rule as the dashboard panel "Share of 5xx answers"
(`toxicity:error_share:rate2m`), which shows 0 during normal traffic.

### ToxicityPredictionShift

**Symptom.** Panel "Share of comments predicted toxic" leaves the band of 2% to 20% (the test split gives 9%). The
moderators' queue is ordered by a model that sees comments unlike its training data, or by a wrong model.

**Diagnosis.**

```bash
curl 127.0.0.1:8000/health
python src/drift.py --current reports/batch.parquet --name incident
```

- A new `model_version` shortly before the alert: the model is the suspect.
- The same model: the comments changed. Panels "Comment length" and "Predicted probability" show how.
- The drift report compares a batch of recent comments with the training data. The API keeps no comment text, so the
  batch has to come from the comment system.

**Mitigation.**

- A new model: roll it back, see [Rollback](#rollback).
- Drift: retrain and let a person approve the result. The retraining reads `data/raw`, not the batch: on unchanged
  data it gives a model with the same metrics, so new labelled comments have to be added there first.

```bash
python src/heal.py check --batch reports/batch.parquet --incident <incident id>
python src/heal.py approve --approved-by <your name>
```

**Escalation.** `check` ends with `gate_failed`, `retrain_failed` or `blocked`: the owner of the model. The retrained
model is not good enough, the retraining itself failed, or three retrains were already started that day. Each needs a
person to look at the data.

**How it was tested.** Fired 207 s after the shifted batch started arriving, share predicted toxic 26%:

```bash
python simulate_drift.py --url http://127.0.0.1:8000 --seconds 420
```

The low side was tested as well. After a restart of the API, with only harmless comments arriving (34 a second, none
predicted toxic), it fired after 165 s with a share of 0%.

### ToxicityApiDown

**Symptom.** `curl 127.0.0.1:8000/health` fails. No predictions at all.

**Diagnosis.**

```bash
kubectl -n mlops get deploy api
kubectl -n mlops get pods -l app=api
kubectl -n mlops describe pods -l app=api
kubectl -n mlops logs deploy/api --tail=50
kubectl -n mlops get pods -l app=mlflow
curl 127.0.0.1:5001/health
```

- `0/0` replicas: the Deployment was scaled to zero.
- Pods exist but are not ready, log says `Model load failed`: MLflow or the registry does not answer. An API pod loads
  its model from MLflow when it starts.
- Pods restart again and again: a bad image.

**Mitigation.**

- Scaled to zero: `kubectl -n mlops scale deploy/api --replicas=2`. In the test the API answered 10.5 s later and the
  alert was gone 14 s after the command.
- A bad image: `kubectl -n mlops rollout undo deploy/api`.
- MLflow does not answer: bring MLflow back first, see [MLflow or the database restarts](#mlflow-or-the-database-restarts).

**Escalation.** At once, it is critical: the owner of the API and the cluster.

**How it was tested.** Fired 99 s after:

```bash
kubectl -n mlops scale deploy/api --replicas=0
```

## When something else breaks

### An API pod dies

Nothing to do by hand. The Deployment starts a replacement, and the Service sends requests only to pods whose
`/health` answers. With one pod killed while two clients were sending, 0 of 19,394 requests failed and two pods were
ready again after 10.5 s:

```bash
kubectl -n mlops delete pod <api pod> --grace-period=0 --force
kubectl -n mlops get pods -l app=api
```

A request that is in flight on the dying pod can still fail, so a client should retry once. If every pod dies,
`ToxicityApiDown` fires.

### The model gets worse

The API keeps no comment text and gets no labels back, so accuracy is not measured live. What shows it instead:

- `ToxicityPredictionShift` and the drift report.
- Moderators reporting that the queue is ordered badly.

What to do:

- A new version went out shortly before: roll it back, see [Rollback](#rollback).
- Otherwise retrain as under `ToxicityPredictionShift`. The quality gate (`params.yaml`: F1 of at least 0.60, ROC AUC
  of at least 0.93, false positive rate on comments that name an identity of at most 0.35) keeps a worse model from
  being promoted.

### Drift

The same path as `ToxicityPredictionShift`: drift report, `src/heal.py check`, a person approves. Every step is one
line in `reports/heal-audit.jsonl`. With `HEAL_WEBHOOK_URL` set the loop also sends a message to the team chat when a
retrain is blocked or fails, when the gate rejects the model, when a version waits for approval and when it is
deployed. In the test the retrained version waited for approval 76 s after `check` started, and `approve` had it
serving 23 s later. What each ending of `check` means is in README section 15.

### MLflow or the database restarts

Running API pods keep serving: the model is in memory. New API pods wait for MLflow before they become ready. The runs,
the registry and the model files are on volumes and survive the restart (checked by deleting the MLflow pod).

```bash
kubectl -n mlops get pods -l app=mlflow
kubectl -n mlops get pods -l app=postgres
curl 127.0.0.1:5001/health
```

## Rollback

Model, 24 s in the test from the first command until `/health` gave only the old version:

```bash
python src/promote.py <previous version> --approved-by <your name>
kubectl -n mlops rollout restart deploy/api
kubectl -n mlops rollout status deploy/api
curl 127.0.0.1:8000/health
```

Image or Deployment change:

```bash
kubectl -n mlops rollout undo deploy/api
```

For about a second after `rollout status` returns, an old pod can still answer.

## Who to call

| Part | Owner |
|------|-------|
| API and cluster | Lukas (lukasja111) |
| Model and data | Lukas (lukasja111) |
| CI/CD | Lukas (lukasja111) |
| Google Cloud (DVC remote, GPU training) | Rokas (kalbasa28) |
| Model card | Rokas (kalbasa28) |
| Requirements and architecture | Nojus (nojusbuc) |
