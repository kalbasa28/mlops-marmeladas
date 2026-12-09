# Running on Windows (PowerShell)

The README's commands are written for macOS/Linux shells. This page gives the PowerShell version of every command
that differs, numbered like the README sections. Commands not listed here (`dvc`, `git`, `terraform`, `python`,
most `kubectl` and `docker` calls) work unchanged. Everything below works in Windows PowerShell 5.1 and PowerShell 7.

## 0. Tools

```powershell
winget install Python.Python.3.14 Kubernetes.kind Hashicorp.Terraform GitHub.cli Google.CloudSDK
```

Also install [Docker Desktop](https://www.docker.com/products/docker-desktop/); it brings `kubectl`. Open a new
terminal afterwards so the PATH changes apply.

PowerShell blocks the venv activation script by default. Allow local scripts once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Line endings: `.gitattributes` checks text files out with LF, and the pipeline writes its outputs with LF, so the
md5 hashes in `dvc.lock` are the same on Windows, macOS and Linux. DVC rewrites `dvc.lock` and `*.dvc` with CRLF on
Windows; Git shows a warning but stores them with LF, so this is not a real change.

## 1. Clone and create the Python environment

```powershell
git clone https://github.com/kalbasa28/mlops-marmeladas.git
cd mlops-marmeladas
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Activate the venv (`.venv\Scripts\Activate.ps1`) in every new terminal.

## 2. Get the raw data

Both options are the same as in the README: `fetch_data.py` uses only the Python standard library.

## 3. Create the cluster and start MLflow

```powershell
kind create cluster --name mlops --config k8s/kind-config.yaml

docker build -f docker/mlflow-server.Dockerfile -t mlflow-server:3.17.1-pg docker/
kind load docker-image mlflow-server:3.17.1-pg --name mlops

kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/policy/
kubectl apply -k k8s/metrics-server
kubectl apply -f k8s/mlflow-config.yaml
$bytes = New-Object byte[] 16
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$pgPassword = -join ($bytes | ForEach-Object { $_.ToString('x2') })
kubectl create secret generic postgres-credentials -n mlops `
  --from-literal=username=mlflow `
  --from-literal=password=$pgPassword
Remove-Variable pgPassword, bytes
kubectl apply -f k8s/postgres.yaml
kubectl apply -f k8s/mlflow.yaml

kubectl wait -n mlops --for=condition=Available deployment/postgres deployment/mlflow --timeout=180s
while (-not (curl.exe -sf http://127.0.0.1:5001/health)) { Start-Sleep 2 }; "OK"
```

To read the PostgreSQL password:

```powershell
$b64 = kubectl get secret postgres-credentials -n mlops -o jsonpath='{.data.password}'
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64))
```

## 4. Configure MLflow access

```powershell
Copy-Item .env.example .env
Get-Content .env | Where-Object { $_ -match '^\s*[^#\s][^=]*=' } | ForEach-Object {
  $name, $value = $_ -split '=', 2
  Set-Item "env:$($name.Trim())" $value.Trim()
}
```

Run the second command in every new terminal (it replaces `set -a && source .env && set +a`).

## 9. Training image (Docker)

```powershell
$IMAGE = (Select-String -Path k8s/train-job.yaml -Pattern 'ghcr.io/kalbasa28/mlops-marmeladas:sha-[0-9a-f]*').Matches[0].Value
docker pull $IMAGE

docker run --rm --network kind `
  -e MLFLOW_TRACKING_URI=http://mlops-control-plane:30500 `
  -e MLFLOW_EXPERIMENT_NAME=toxicity `
  -v "${PWD}\data\raw:/app/data/raw:ro" `
  $IMAGE
```

Lint and tests (PowerShell 5.1 has no `&&`):

```powershell
pip install -r requirements.txt -r requirements/api.txt -r requirements/dev.txt
ruff check .; if ($?) { ruff format --check . }
pytest
```

## 10. DVC remote on Google Cloud Storage (Terraform)

The bucket commands work unchanged in PowerShell, `cd ../..` and `"$(terraform ... output -raw dvc_remote_url)"` included.

GPU training, the workflow's settings as repository variables:

```powershell
$vars = terraform -chdir=terraform/gcs output -json gpu_workflow_variables | Out-String | ConvertFrom-Json
$vars.PSObject.Properties | ForEach-Object { gh variable set $_.Name --body $_.Value }
```

To bring a run into the team MLflow server, download its folder and import the local copy:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
gcloud storage cp --recursive "gs://<project_id>-training-runs/gpu-train-<run id>-<attempt>" .
python src/import_gpu_run.py "gpu-train-<run id>-<attempt>"
```

## 11. Training as a Kubernetes Job

The `train-params` ConfigMap command (`kubectl create configmap ... | kubectl apply -f -`) works unchanged.
`kubectl edit` opens Notepad.

## 12. Inference API

In Windows PowerShell 5.1, `curl` is an alias of `Invoke-WebRequest`. Call `curl.exe`, or use `Invoke-RestMethod`:

```powershell
curl.exe 127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body '[
  {"text": "You are a stupid idiot."}, {"text": "Thank you, this article was very helpful."}]'
```

Monitoring: install Helm with `winget install Helm.Helm`. The README block is bash only. The PowerShell form:

```powershell
kubectl create namespace monitoring
$bytes = New-Object byte[] 16
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$grafanaPassword = -join ($bytes | ForEach-Object { $_.ToString('x2') })
kubectl create secret generic grafana-admin -n monitoring `
  --from-literal=admin-user=admin `
  --from-literal=admin-password=$grafanaPassword
Remove-Variable grafanaPassword, bytes
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm install prometheus prometheus-community/kube-prometheus-stack --version 94.5.0 `
  -n monitoring -f k8s/monitoring/values.yaml --wait --timeout 10m
kubectl apply -k k8s/monitoring
```

To read the Grafana password:

```powershell
$b64 = kubectl get secret grafana-admin -n monitoring -o jsonpath='{.data.admin-password}'
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64))
```

## 13. CI/CD

The deploy and rollback commands work unchanged; use `curl.exe` instead of `curl`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (section 0) |
| `python` opens the Microsoft Store, or `dvc repro` fails with `python: not found` | The venv is not active: `.venv\Scripts\Activate.ps1` |
| `curl`: `A parameter cannot be found that matches parameter name 'sf'` | `curl` is `Invoke-WebRequest` in PowerShell 5.1: type `curl.exe` |
| `The token '&&' is not a valid statement separator` | PowerShell 5.1: use `;` and `if ($?) { ... }`, or install PowerShell 7 |
| `dvc status` shows every stage changed right after a clone | The clone predates `.gitattributes`. Run `git rm -r --cached . -q; git reset --hard` once (commit your work first) |
| `kind` or `terraform` not found right after `winget install` | Open a new terminal; the PATH is read at start |
