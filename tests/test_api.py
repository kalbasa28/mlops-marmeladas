import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import MAX_COMMENTS, MAX_TEXT_LENGTH, app, serving

INSULT = {"text": "You are a stupid idiot."}
THANKS = {"text": "Thank you, this article was very helpful."}
SECRET_TEXT = "nobody else should ever read this sentence"


class ToxicWhenItSaysIdiot:
    def predict_proba(self, rows):
        assert list(rows.columns) == ["text"]
        toxic = np.array([0.9 if "idiot" in text else 0.1 for text in rows["text"]])
        return np.column_stack([1 - toxic, toxic])


@pytest.fixture
def client():
    serving.update(model=ToxicWhenItSaysIdiot(), threshold=0.5, version="42")
    yield TestClient(app)
    serving.clear()


def metric(client: TestClient, name: str) -> float:
    match = re.search(rf"^{re.escape(name)} (\S+)$", client.get("/metrics").text, re.MULTILINE)
    return float(match.group(1)) if match else 0.0


def test_health_reports_served_version(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "42"}


def test_predict_returns_a_label_and_probability_per_comment(client):
    response = client.post("/predict", json=[INSULT, THANKS])
    assert response.status_code == 200
    assert response.json() == {
        "model_version": "42",
        "predictions": [{"toxic": True, "probability": 0.9}, {"toxic": False, "probability": 0.1}],
    }


def test_the_cut_off_comes_from_the_model(client):
    serving["threshold"] = 0.95
    assert client.post("/predict", json=[INSULT]).json()["predictions"][0]["toxic"] is False


@pytest.mark.parametrize(
    "body",
    [
        [],
        [{"text": ""}],
        [{"text": "x" * (MAX_TEXT_LENGTH + 1)}],
        [THANKS] * (MAX_COMMENTS + 1),
        [{"comment": "the wrong field"}],
        THANKS,
    ],
)
def test_predict_rejects_invalid_input(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_metrics_count_predictions_but_never_keep_the_text(client, capsys):
    toxic_before = metric(client, 'toxicity_predictions_total{label="toxic"}')
    ok_before = metric(client, 'toxicity_predictions_total{label="ok"}')

    client.post("/predict", json=[INSULT, {"text": SECRET_TEXT}])

    assert metric(client, 'toxicity_predictions_total{label="toxic"}') == toxic_before + 1
    assert metric(client, 'toxicity_predictions_total{label="ok"}') == ok_before + 1
    exposed = client.get("/metrics").text
    assert 'toxicity_api_requests_total{endpoint="/predict",status="200"}' in exposed
    assert SECRET_TEXT not in exposed
    assert SECRET_TEXT not in capsys.readouterr().out
