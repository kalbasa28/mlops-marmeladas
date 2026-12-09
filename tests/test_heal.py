import http.server
import json
import subprocess
import threading

import pytest
from conftest import FPR_IDENTITY, GATE

import heal
from train import REGISTERED_MODEL_NAME

BATCH = "batch.parquet"
INCIDENT = "DR-1"
APPROVER = "tester"


@pytest.fixture
def loop(registry, train_version, tmp_path, monkeypatch):
    columns = 5
    state = {"share": 1.0, "f1": 0.7, "rollouts": 0}

    def retrain() -> str:
        version = train_version(f1=state["f1"])
        (tmp_path / "metrics.json").write_text(json.dumps({"f1": state["f1"], "fpr_identity": FPR_IDENTITY}))
        return registry.get_model_version(REGISTERED_MODEL_NAME, version).run_id

    monkeypatch.setattr(heal, "AUDIT_LOG", tmp_path / "audit.jsonl")
    monkeypatch.setattr(heal, "PENDING", tmp_path / "pending.json")
    monkeypatch.setattr(heal, "METRICS_FILE", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(heal, "load_gate", lambda: GATE)
    monkeypatch.setattr(
        heal, "drift_report", lambda batch, name: {"count": columns * state["share"], "share": state["share"]}
    )
    monkeypatch.setattr(heal, "retrain", retrain)
    monkeypatch.setattr(heal, "rollout", lambda: state.update(rollouts=state["rollouts"] + 1))
    return state


@pytest.fixture
def chat(monkeypatch):
    received = []

    class Chat(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["text"])
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Chat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HEAL_WEBHOOK_URL", f"http://127.0.0.1:{server.server_port}")
    yield received
    server.shutdown()
    server.server_close()


def steps() -> list[str]:
    return [json.loads(line)["step"] for line in heal.AUDIT_LOG.read_text().splitlines()]


def versions(registry) -> int:
    return len(registry.search_model_versions(f"name = '{REGISTERED_MODEL_NAME}'"))


def check(registry) -> str:
    return heal.check(registry, BATCH, INCIDENT)


def test_no_drift_means_no_retraining(registry, loop):
    below_the_limit = 0.2
    loop["share"] = below_the_limit
    assert check(registry) == "no_action"
    assert steps() == ["monitor", "no_action"]
    assert versions(registry) == 0


def test_drift_retrains_and_waits_for_a_person(registry, loop):
    assert check(registry) == "pending_approval"
    assert registry.get_registered_model(REGISTERED_MODEL_NAME).aliases == {}
    assert loop["rollouts"] == 0

    assert heal.approve(registry, APPROVER) == "deployed"
    champion = registry.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    assert champion.tags["approved_by"] == APPROVER and champion.tags["incident"] == INCIDENT
    assert loop["rollouts"] == 1
    assert steps() == ["monitor", "retrain", "pending_approval", "deployed"]


def test_a_retrained_model_below_the_gate_never_waits_for_approval(registry, loop):
    below_the_gate = 0.4
    loop["f1"] = below_the_gate
    assert check(registry) == "gate_failed"
    assert steps() == ["monitor", "retrain", "gate_failed"]
    with pytest.raises(SystemExit, match="Nothing waits"):
        heal.approve(registry, APPROVER)


def test_no_more_than_three_retrains_a_day(registry, loop):
    for _ in range(heal.MAX_RETRAINS_PER_DAY):
        assert check(registry) == "pending_approval"
    assert check(registry) == "blocked"
    assert versions(registry) == heal.MAX_RETRAINS_PER_DAY


def test_a_failed_retrain_is_logged_and_counted(registry, loop, monkeypatch):
    def broken() -> str:
        raise subprocess.CalledProcessError(1, ["dvc", "repro", "--force"])

    monkeypatch.setattr(heal, "retrain", broken)
    for _ in range(heal.MAX_RETRAINS_PER_DAY):
        assert check(registry) == "retrain_failed"
    assert steps()[:3] == ["monitor", "retrain", "retrain_failed"]
    assert check(registry) == "blocked"
    assert versions(registry) == 0


def test_a_waiting_version_sends_one_message(registry, loop, chat):
    assert check(registry) == "pending_approval"
    assert len(chat) == 1
    assert chat[0].startswith(f"Self-healing pending_approval: incident={INCIDENT}, version=1")


def test_a_chat_that_is_down_does_not_stop_the_loop(registry, loop, monkeypatch):
    dead_chat = "http://127.0.0.1:9"
    monkeypatch.setenv("HEAL_WEBHOOK_URL", dead_chat)
    assert check(registry) == "pending_approval"
    assert steps() == ["monitor", "retrain", "pending_approval"]
