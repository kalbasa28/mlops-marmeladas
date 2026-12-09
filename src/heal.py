import argparse
import json
import os
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from mlflow import MlflowClient

import promote
from gate import gate_failures, load_gate
from train import REGISTERED_MODEL_NAME

AUDIT_LOG = Path("reports/heal-audit.jsonl")
PENDING = Path("reports/heal-pending.json")
METRICS_FILE = "metrics.json"
RUN_ID_FILE = "models/run_id.txt"
# Share of drifted columns that counts as drift
DRIFT_SHARE = 0.5
MAX_RETRAINS_PER_DAY = 3
# Steps that send a message
NOTIFY = ("blocked", "retrain_failed", "gate_failed", "pending_approval", "deployed")


# One JSON line per step
def audit(step: str, **details) -> None:
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "step": step, **details}
    with AUDIT_LOG.open("a", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry))
    if step in NOTIFY:
        notify(step, details)


# Message to the team chat, only with HEAL_WEBHOOK_URL
def notify(step: str, details: dict) -> None:
    url = os.environ.get("HEAL_WEBHOOK_URL")
    if not url:
        return
    text = f"Self-healing {step}: " + ", ".join(f"{key}={value}" for key, value in details.items())
    request = urllib.request.Request(
        url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"}
    )
    # A chat that is down never stops the loop
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
    except OSError as error:
        print(f"Message not sent: {error}")


def retrains_today() -> int:
    if not AUDIT_LOG.exists():
        return 0
    today = datetime.now(UTC).date().isoformat()
    entries = [json.loads(line) for line in AUDIT_LOG.read_text().splitlines()]
    return sum(entry["step"] == "retrain" and entry["at"].startswith(today) for entry in entries)


# Late import, only check needs Evidently
def drift_report(batch: str, name: str) -> dict[str, float]:
    from drift import run

    return run(batch, name)


def retrain() -> str:
    subprocess.run(["dvc", "repro", "--force"], check=True)
    return Path(RUN_ID_FILE).read_text().strip()


def rollout() -> None:
    subprocess.run(["kubectl", "-n", "mlops", "rollout", "restart", "deploy/api"], check=True)
    subprocess.run(["kubectl", "-n", "mlops", "rollout", "status", "deploy/api", "--timeout=300s"], check=True)


# Drift, retrain, gate, then wait for approval
def check(client: MlflowClient, batch: str, incident: str) -> str:
    drifted = drift_report(batch, incident)
    audit("monitor", incident=incident, batch=batch, **drifted)
    if drifted["share"] < DRIFT_SHARE:
        audit("no_action", incident=incident)
        return "no_action"

    if retrains_today() >= MAX_RETRAINS_PER_DAY:
        audit("blocked", incident=incident, reason=f"{MAX_RETRAINS_PER_DAY} retrains today already")
        return "blocked"

    # A new attempt drops the waiting version
    PENDING.unlink(missing_ok=True)
    audit("retrain", incident=incident)
    try:
        run_id = retrain()
    except subprocess.CalledProcessError as error:
        audit("retrain_failed", incident=incident, exit_code=error.returncode)
        return "retrain_failed"

    with open(METRICS_FILE) as f:
        metrics = json.load(f)
    failures = gate_failures(metrics, load_gate())
    if failures:
        audit("gate_failed", incident=incident, run_id=run_id, failures=failures)
        return "gate_failed"

    version = str(client.search_model_versions(f"run_id = '{run_id}'")[0].version)
    client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "incident", incident)
    PENDING.write_text(json.dumps({"incident": incident, "version": version, "run_id": run_id}) + "\n")
    audit("pending_approval", incident=incident, version=version, run_id=run_id, f1=metrics["f1"])
    return "pending_approval"


# Approval and deploy
def approve(client: MlflowClient, approved_by: str) -> str:
    if not PENDING.exists():
        sys.exit("Nothing waits for approval: run check first.")
    pending = json.loads(PENDING.read_text())

    promote.promote(client, pending["version"], approved_by)
    rollout()
    PENDING.unlink()
    audit("deployed", incident=pending["incident"], version=pending["version"], approved_by=approved_by)
    return "deployed"


def main() -> None:
    if "MLFLOW_TRACKING_URI" not in os.environ:
        sys.exit("MLFLOW_TRACKING_URI is not set, e.g. export MLFLOW_TRACKING_URI=http://127.0.0.1:5001")

    parser = argparse.ArgumentParser(description="Self-healing loop: drift check, retrain, gate, approval, deploy.")
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser("check", help="retrain when the batch drifted, then wait for approval")
    check_parser.add_argument("--batch", default="reports/batch.parquet", help="a batch of comments with a text column")
    check_parser.add_argument("--incident", default=datetime.now(UTC).strftime("DR-%Y%m%d-%H%M%S"))
    approve_parser = commands.add_parser("approve", help="promote the waiting version and restart the API")
    approve_parser.add_argument("--approved-by", required=True, help="who approves this version for production")
    args = parser.parse_args()

    client = MlflowClient()
    status = check(client, args.batch, args.incident) if args.command == "check" else approve(client, args.approved_by)
    sys.exit(1 if status in ("blocked", "gate_failed", "retrain_failed") else 0)


if __name__ == "__main__":
    main()
