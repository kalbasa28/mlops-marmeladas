import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

import api
import promote
from train import REGISTERED_MODEL_NAME

COMMENTS = [{"text": "you are a stupid idiot"}, {"text": "thank you for the article"}]
APPROVER = "tester"


def champion(client: MlflowClient):
    return client.get_model_version_by_alias(REGISTERED_MODEL_NAME, promote.ALIAS)


def champion_version(client: MlflowClient) -> str:
    return str(champion(client).version)


def test_promote_records_who_approved_it(registry, train_version):
    version = train_version(f1=0.7)
    promote.promote(registry, version, APPROVER)
    assert champion_version(registry) == version
    assert champion(registry).tags["approved_by"] == APPROVER
    assert champion(registry).tags["approved_at"]


def test_a_version_below_the_gate_is_never_promoted(registry, train_version):
    good, bad = train_version(f1=0.7), train_version(f1=0.4)
    promote.promote(registry, good, APPROVER)
    with pytest.raises(SystemExit, match="quality gate FAILED"):
        promote.promote(registry, bad, APPROVER)
    assert champion_version(registry) == good
    assert "approved_by" not in registry.get_model_version(REGISTERED_MODEL_NAME, bad).tags


def test_api_serves_the_champion_and_rollback_is_promoting_the_older_version(registry, train_version):
    older, newer = train_version(f1=0.7), train_version(f1=0.8)

    promote.promote(registry, newer, APPROVER)
    with TestClient(api.app) as client:
        assert client.get("/health").json()["model_version"] == newer
        body = client.post("/predict", json=COMMENTS).json()
        assert [prediction["toxic"] for prediction in body["predictions"]] == [True, False]

    promote.promote(registry, older, APPROVER)
    with TestClient(api.app) as client:
        assert client.get("/health").json()["model_version"] == older
