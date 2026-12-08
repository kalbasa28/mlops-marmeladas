import json
import subprocess

import pytest
from conftest import GATE

import heal
from train import REGISTERED_MODEL_NAME


# Loop with stand-ins for drift, retrain, rollout
@pytest.fixture
def loop(registry, train_version, tmp_path, monkeypatch):
    state = {"share": 1.0, "f1": 0.7, "rollouts": 0}

    def retrain() -> str:
        version = train_version(f1=state["f1"])
        (tmp_path / "metrics.json").write_text(json.dumps({"f1": state["f1"], "fpr_identity": 0.2}))
        return registry.get_model_version(REGISTERED_MODEL_NAME, version).run_id

    monkeypatch.setattr(heal, "AUDIT_LOG", tmp_path / "audit.jsonl")
    monkeypatch.setattr(heal, "PENDING", tmp_path / "pending.json")
    monkeypatch.setattr(heal, "METRICS_FILE", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(heal, "load_gate", lambda: GATE)
    monkeypatch.setattr(
        heal, "drift_report", lambda batch, name: {"count": 5 * state["share"], "share": state["share"]}
    )
    monkeypatch.setattr(heal, "retrain", retrain)
    monkeypatch.setattr(heal, "rollout", lambda: state.update(rollouts=state["rollouts"] + 1))
    return state


def steps() -> list[str]:
    return [json.loads(line)["step"] for line in heal.AUDIT_LOG.read_text().splitlines()]


def versions(registry) -> int:
    return len(registry.search_model_versions(f"name = '{REGISTERED_MODEL_NAME}'"))


def test_no_drift_means_no_retraining(registry, loop):
    loop["share"] = 0.2
    assert heal.check(registry, "batch.parquet", "DR-1") == "no_action"
    assert steps() == ["monitor", "no_action"]
    assert versions(registry) == 0


def test_drift_retrains_and_waits_for_a_person(registry, loop):
    assert heal.check(registry, "batch.parquet", "DR-2") == "pending_approval"
    assert registry.get_registered_model(REGISTERED_MODEL_NAME).aliases == {}
    assert loop["rollouts"] == 0

    assert heal.approve(registry, "tester") == "deployed"
    champion = registry.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    assert champion.tags["approved_by"] == "tester" and champion.tags["incident"] == "DR-2"
    assert loop["rollouts"] == 1
    assert steps() == ["monitor", "retrain", "pending_approval", "deployed"]


def test_a_retrained_model_below_the_gate_never_waits_for_approval(registry, loop):
    loop["f1"] = 0.4
    assert heal.check(registry, "batch.parquet", "DR-3") == "gate_failed"
    assert steps() == ["monitor", "retrain", "gate_failed"]
    with pytest.raises(SystemExit, match="Nothing waits"):
        heal.approve(registry, "tester")


def test_no_more_than_three_retrains_a_day(registry, loop):
    for _ in range(heal.MAX_RETRAINS_PER_DAY):
        assert heal.check(registry, "batch.parquet", "DR-4") == "pending_approval"
    assert heal.check(registry, "batch.parquet", "DR-4") == "blocked"
    assert versions(registry) == heal.MAX_RETRAINS_PER_DAY


def test_a_failed_retrain_is_logged_and_counted(registry, loop, monkeypatch):
    def broken() -> str:
        raise subprocess.CalledProcessError(1, ["dvc", "repro", "--force"])

    monkeypatch.setattr(heal, "retrain", broken)
    for _ in range(heal.MAX_RETRAINS_PER_DAY):
        assert heal.check(registry, "batch.parquet", "DR-5") == "retrain_failed"
    assert steps()[:3] == ["monitor", "retrain", "retrain_failed"]
    assert heal.check(registry, "batch.parquet", "DR-5") == "blocked"
    assert versions(registry) == 0
