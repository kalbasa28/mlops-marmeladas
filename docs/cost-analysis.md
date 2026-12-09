# Cost analysis: Google Cloud

What this system would cost a month on Google Cloud, compared with what the team pays today. All prices are Google's
list prices in USD for `europe-central2` (Warsaw, where the DVC bucket already is), read from the price pages on
2026-12-06, without tax and without committed use discounts. A month is 730 hours.

## Assumptions

| What | Value | Where it comes from |
|------|-------|---------------------|
| Traffic | 1,000,000 comments a month, about 0.4 requests per second on average | A mid-size news site; an assumption |
| Data | About 1 KiB in and 1 KiB out per comment with the HTTP headers, so about 1 GiB each way a month | An assumption on the safe side: a comment has about 300 characters |
| One API replica | answers about 450 requests per second, p95 2.5 ms | `docs/inference-api.md`, local run |
| API | 2 replicas, each requesting 0.25 vCPU and 0.5 GiB | `k8s/api.yaml`, `k8s/hpa.yaml` |
| MLflow and PostgreSQL | 0.3 vCPU and 0.75 GiB together, 3 GiB of disk | `k8s/mlflow.yaml`, `k8s/postgres.yaml` |
| Monitoring stack | 1 vCPU and 2 GiB | An assumption on the safe side: at rest on the kind cluster its six pods used 0.04 vCPU and 0.8 GiB (`kubectl top pods -n monitoring`, 2026-12-06) |
| Training Job | 0.5 vCPU and 4 GiB for about 2 minutes per run | `k8s/train-job.yaml`, pipeline time 71 s |
| Raw data | 0.39 GiB in Cloud Storage | `data/raw`, 422,061,071 bytes |

The traffic is far below what the minimum of 2 replicas can answer, so the bill is the cost of keeping the system up,
not the cost of the requests. Ten times the traffic (3.8 requests per second) would add only 1.26 USD, for the data.

## Unit prices

| Service | Price |
|---------|-------|
| Cloud Storage, Standard class | $0.023 per GiB per month |
| Artifact Registry | first 0.5 GiB free, then $0.10 per GiB per month |
| Cloud Run, billed per request | $0.0000336 per vCPU-second and $0.0000035 per GiB-second while a request is handled, $0.40 per million requests; a warm idle instance costs $0.0000035 per vCPU-second and per GiB-second; billed time is rounded up to 100 ms |
| Cloud Run free tier, per month | 180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests |
| GKE cluster fee | $0.10 per cluster per hour; a monthly credit of $74.40 covers one zonal or Autopilot cluster |
| GKE Autopilot | $0.0573 per vCPU per hour and $0.0063421 per GiB per hour of pod requests; Spot pods $0.0172 and $0.0019026 |
| Compute Engine `e2-standard-4` (4 vCPU, 16 GiB) | $0.16216752 per hour, $118.38 per month |
| Balanced persistent disk | $0.13 per GiB per month |
| Load balancer, one regional forwarding rule (what a `LoadBalancer` Service makes) | $0.025 per hour for each of the first 5 rules; data processed $0.01 per GiB in and out; its external IP address costs nothing |
| External IPv4 address on a VM | $0.005 per hour |
| Internet data transfer out, Premium Tier, to Europe | $0.12 per GiB for the first 1,024 GiB a month |
| NVIDIA T4 on a VM | $0.41 per hour, $0.246 on a Spot VM |
| Compute Engine `n1-standard-4` (4 vCPU, 15 GiB), Spot | $0.01306 per vCPU per hour and $0.001745 per GiB per hour, $0.0784 per hour; on demand $0.2299 |

Sources: `cloud.google.com/storage/pricing`, `cloud.google.com/artifact-registry/pricing`,
`cloud.google.com/run/pricing` (Warsaw is a Tier 2 region), `cloud.google.com/kubernetes-engine/pricing`,
`cloud.google.com/products/compute/pricing/general-purpose`, `cloud.google.com/compute/disks-image-pricing`,
`cloud.google.com/products/compute/gpus-pricing`, `cloud.google.com/load-balancing/pricing`,
`cloud.google.com/vpc/network-pricing`.

## Monthly estimate

| Option | What runs there | USD per month | USD per 1,000 comments |
|--------|-----------------|---------------|------------------------|
| Today: local kind cluster and a Cloud Storage bucket | Only the DVC remote; images are on GHCR, free for a public repository | 0.01 | 0 |
| Today, with a weekly GPU training run | The above, plus 4.3 runs a month on a Spot T4 (see "GPU training on a Spot VM" below) | 0.19 | 0 |
| Cloud Run, scaled to zero | Only the API, 1 vCPU and 1 GiB per instance | 0.12 for the data out inside the free tier, 4.23 without it | 0.004 |
| Cloud Run, one warm instance | Only the API | 18.52 idle with the data out, plus up to 4.11 for the requests | 0.02 |
| GKE Autopilot | Everything, with the manifests of this repository and a load balancer for the API | 111.43 | 0.11 |
| One `e2-standard-4` VM with kind | Everything, with the manifests of this repository | 128.65 with a 50 GiB disk and its external IP address | 0.13 |

Cloud Run needs no load balancer: each service gets its own HTTPS address. The VM needs none either, its external
IP address is enough. All options pay for the data sent out.

How the Autopilot sum is built:

| Part | vCPU | GiB | USD per month |
|------|------|-----|---------------|
| API, 2 replicas | 0.5 | 1.0 | 25.54 |
| MLflow and PostgreSQL | 0.3 | 0.75 | 16.02 |
| Monitoring stack (assumed) | 1.0 | 2.0 | 51.09 |
| Disks, 3 GiB | | | 0.39 |
| Cluster fee, $73.00 | | | 0, covered by the monthly credit |
| One training run | 0.5 | 4.0 | 0.002 |
| Load balancer: forwarding rule | | | 18.25 |
| Load balancer: 2 GiB of data processed | | | 0.02 |
| Data sent out, 1 GiB | | | 0.12 |

## GPU training on a Spot VM (measured)

`.github/workflows/gpu-train.yml` runs the whole pipeline on an `n1-standard-4` Spot VM with one T4, then deletes the
VM (`terraform/gcs/gpu.tf`). It asks for the VM in `europe-central2` first and, when no Spot T4 is free there, in
three more European regions. The prices below are from the Cloud Billing catalog for Warsaw (`europe-central2`), read
on 2026-12-08. The times are from run `gpu-train-48133535351-1` on 2026-12-08: the VM's startup log in Cloud Logging
and the `instances.insert`/`instances.delete` entries of the Compute Engine audit log.

| Part of the VM | Spot, USD per hour | On demand, USD per hour |
|----------------|--------------------|-------------------------|
| `n1-standard-4`: 4 vCPU, 15 GiB | 0.0784 | 0.2299 |
| NVIDIA T4 | 0.2460 | 0.4100 |
| Balanced persistent disk, 50 GiB | 0.0089 | 0.0089 |
| External IPv4 address | 0.0050 | 0.0050 |
| Total | 0.3383 | 0.6538 |

Where the time of one run goes:

| Step | Time |
|------|------|
| VM requested, created and booted | 47 s |
| GPU driver installed (`cos-extensions install gpu`) | 53 s |
| MLflow and training images pulled | 64 s |
| Pipeline: download the data, prepare, train, evaluate | 3 min 07 s |
| gcloud image pulled, results uploaded | 56 s |
| VM deleted | 54 s |
| Total, from the request to the VM gone | 7 min 41 s |
| Billed: from the VM running to the VM gone | 7 min 07 s (427 s) |

| Cost | USD |
|------|-----|
| One run on a Spot VM, 427 s | 0.040 |
| The same run on demand | 0.078 |
| The same run on a Spot VM without the T4 | 0.011 |
| Results of one run in Cloud Storage: 24.9 MB, kept 90 days | 0.0005 per month |
| A weekly run, 4.3 runs a month, with 13 runs kept | 0.18 per month |
| The GitHub Actions job that starts and waits for the VM, about 8.5 minutes | 0, free for a public repository |

- The T4 is 73 % of the hourly price, but the model does not use it: the MLflow run logged
  `system/gpu_0_utilization_percentage` at 0 % in all 88 samples and 453 MiB of GPU memory in use. TF-IDF with
  logistic regression trains on the CPU.
- 59 % of the time is fixed overhead around the pipeline: booting, the driver, three container images and deleting the VM.
  A custom VM image with all of them already in it would save about 2.7 minutes, or 0.015 USD per run, which does not
  pay for building and keeping that image up to date.
- On the n1 VM the pipeline took 3 min 07 s with the data download. The Job on the local kind cluster, which also
  downloads the data, took 94 s and 95 s (NFR-19 in [requirements.md](requirements.md)); `dvc repro --force` on data
  already on disk took 71 s (NFR-03). The n1 vCPUs are older and slower.
- A Spot VM costs half as much, but Google can take it back at any time and it may not be available. The first run
  found no Spot T4 in either `europe-central2` zone, so the workflow tries T4 zones in three more European regions.
  A run stopped this way loses at most its 0.04 USD and is started again; the VM is deleted, never left running.
  Every VM is deleted after 2 hours at the latest (`max_run_duration`), which caps one run at 0.68 USD on a Spot VM.

## Managed and self-managed

| Option | Setup | Running it | Catch |
|--------|-------|------------|-------|
| Cloud Run | Low: one service | Low | Only the API fits. MLflow, the registry and monitoring need another home, and the HPA, NetworkPolicy and Pod Security settings do not carry over. Scaled to zero, the first request after a pause waits for the container and the model load, which breaks the latency requirement |
| GKE Autopilot | Medium: a cluster, the same `kubectl apply` | Low: Google runs the nodes | Pods are billed by their requests, so every pod of the monitoring chart needs explicit requests. The load balancer in front of the API alone costs 18.25 a month |
| VM with kind | Medium: a VM, then the README from step 1 | High: the team patches the VM and the cluster | One machine, so no node failure is survived; the most expensive option at this size |

## What would lower the bill

- The monitoring stack is nearly half of the Autopilot sum (51.09 of 111.43). Measuring its real use and setting
  requests to match is the first saving.
- The API replicas keep no state, so they can run as Spot pods: 7.67 instead of 25.54 a month, which brings the
  Autopilot sum to 93.56. The HPA minimum of 2 and `maxUnavailable: 0` keep the service up when one pod is taken
  away.
- The T4 is 73 % of the price of a GPU training run and sits idle. Running the same workflow without the T4 would
  cost 0.011 instead of 0.040 USD per run.

## Decision

The team runs the system on a local kind cluster and pays only for the Cloud Storage bucket, about one cent a month:
the course asks for a local cluster, and the traffic is a demo. For a real site with a million comments a month the
choice would be GKE Autopilot at about 111 USD a month, or 94 with the API on Spot pods. It runs the manifests of this
repository unchanged, so the autoscaling, the security policies and the monitoring that the requirements ask for stay
as they were tested. Cloud Run is cheaper for the API alone, but everything around the API would have to be rebuilt in
another way.

The new customer trial credit of 300 USD lasts for its full 90 days on any of these options.
