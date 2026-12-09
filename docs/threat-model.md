# Threat model

What could go wrong with this system, what stops it today and what is left open. The diagram and the components are
in [architecture.md](architecture.md). Impact and likelihood are rated low (L), medium (M) or high (H).

## What is protected

| Asset | Why it matters |
|-------|----------------|
| The served model, `toxicity@champion` | It orders the moderators' queue |
| Training data and its lineage | A model is only as good as the data it can be traced to |
| MLflow database and artifacts | Runs, model versions and the approval records |
| PostgreSQL credentials | Full access to the tracking data |
| Container images | They are the code that runs in the cluster |
| Comment text in requests | A comment can name a person |
| CI secrets | The registry token of a workflow run |
| Google Cloud project | It holds the DVC bucket, and paid machines can be started in it |

## Where trust changes

- Client to API: the NodePort `127.0.0.1:8000`. Anything can arrive in a request body.
- Developer machine to cluster: `kubectl` and the MLflow port `127.0.0.1:5001`. No login on either.
- GitHub to registry: CI builds and pushes the images.
- GitHub to Google Cloud: the GPU training workflow logs in without a stored key (Workload Identity Federation) and
  starts a VM.
- Internet to cluster: the Job downloads the data from Hugging Face, the node pulls images.

## Threats

| # | Area | Threat | Asset | Impact | Likelihood | What stops it today | Left open |
|---|------|--------|-------|--------|------------|---------------------|-----------|
| T1 | Supply chain | A dependency or base image with a known hole ships in an image | Images | H | M | Every package pinned with `==`, GitHub Actions pinned by commit, multi-stage build, Trivy stops the build on a fixable CRITICAL finding | HIGH findings only reported; the base image is pinned by tag, not by digest; the MLflow server image (the upstream image plus the PostgreSQL driver) is built on the kind machine and never scanned |
| T2 | Supply chain | The dataset is changed upstream, or a different file is downloaded | Data | H | L | Pinned revision, sha256 of every file checked in `src/fetch_data.py`, DVC md5, the data contract in `prepare` | Label noise that is already in the pinned revision |
| T3 | Admission | A container runs as root in `mlops` | Cluster | M | M | The Pod Security Standard `restricted` on the namespace refuses pods that could run as root, escalate privileges or keep extra capabilities, also when only one container breaks the rule; every workload sets `runAsNonRoot`, drops all capabilities and forbids privilege escalation; the API has a read-only root filesystem | Other namespaces are not covered; images with a moving tag such as `:latest` are not refused (CI always pins `sha-<commit>`) |
| T4 | Secrets and network | The database password leaks, or another pod talks to the database | Credentials, MLflow data | H | L | The Secret is created by hand with a random value and never committed; manifests only reference it; MLflow reads the password from `PGPASSWORD`, so it is not on its command line; the NetworkPolicy lets only MLflow reach port 5432; PostgreSQL has no port outside the cluster | Secrets are not encrypted at rest in kind |
| T5 | Registry | Someone points `@champion` at a bad model | Served model | H | L | `promote.py` checks the gate and records who approved; the API pins the version at start and shows it in `/health`; the alert on the predicted toxic share | MLflow itself has no login: whoever reaches port 5001 can move the alias without `promote.py`. The port is bound to `127.0.0.1` only |
| T6 | Model attacks | A writer hides an insult from the model with misspellings | Model quality | M | H | A person still reads the queue, the model only orders it; the share of comments predicted toxic is monitored | Measured on the cluster: "You are a stupid idiot." scores 1.00, "You are a stup1d id1ot." scores 0.71 and is not flagged. No training against this |
| T7 | Model attacks | Very large or very many requests take the API down | Availability | M | M | At most 64 comments of 10,000 characters per request, else 422; CPU and memory limits; 2 to 6 replicas; the latency alert | No rate limit and no login on `/predict` |
| T8 | Data and privacy | Comment text ends up in logs, metrics or reports | Comment text | M | L | The API keeps only lengths, probabilities and labels; a test checks that no text reaches metrics or logs, another that the saved drift reports hold none; drift reports are built from derived columns only | What the calling site does with its own copy |
| T9 | Fairness | Comments that name an identity are flagged more often | Commenters | M | H | The gate caps the false positive rate on such comments at 0.35 (measured 0.18, against 0.04 on all non-toxic comments); a person decides | Measured on the cluster: "I am a gay man and I liked this article." scores 0.95 and is flagged |
| T10 | CI/CD | A workflow run publishes or pins code nobody reviewed | Images, `main` | H | L | Minimal `permissions` per job, `persist-credentials: false`, images are pushed and pinned only from `main`, CI holds no cloud key | `main` has no branch protection, so a direct push needs no review |
| T11 | CI/CD | A workflow run starts machines in the Google Cloud project that nobody asked for | Google Cloud project | M | L | No key is stored: the login accepts only tokens of this repository; the workflow's account `gpu-launcher` can run VMs as `gpu-trainer` and as no other account; `gpu-trainer` can read and write the runs bucket, write logs and delete VMs named `gpu-train-*`, nothing else; the VM is a Spot VM that deletes itself and is deleted after 2 hours at the latest | The login accepts a run of any workflow on any branch of the repository, so everyone with write access can start VMs; `gpu-launcher` is instance admin for the whole project, not only for the `gpu-train` template; the workflow's input can name any image to run on the VM |

## Security requirements and the threats they answer

| Requirement | Threat |
|-------------|--------|
| NFR-17: no credentials in the workload manifests | T4 |
| NFR-28: no comment text leaves the request | T8 |
| NFR-30: unsafe pods never start in `mlops` | T3 |
| NFR-31: only MLflow reaches the database | T4 |
| NFR-32: no image ships with a fixable critical vulnerability | T1 |
| NFR-25: false alarms on comments that name an identity stay under a ceiling | T9 |
| NFR-33: the self-healing loop never changes what is served on its own | T5 |

## Compliance

The comments are public, licensed CC0 and carry no author or user id, but a comment can name a person, so the text is
treated as personal data: the service does not store or log it. Per prediction nothing is kept; only counters and
histograms of lengths, probabilities and labels exist. Under the EU AI Act the system is, in the team's reading, not a
high-risk system: ordering a moderation queue is not one of the Annex III uses, and a person makes every removal
decision. That reading would change if the model removed comments on its own. The fairness risk (T9) is the one the
team would address first before real use.
