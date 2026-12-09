import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import MAX_COMMENTS, MAX_TEXT_LENGTH, app, serving

INSULT = {"text": "You are as dumb as they come. A stunning example of an idiot."}
THANKS = {"text": "This article was helpful to me, thank you!"}
SECRET_TEXT = "super secret text for super secret things"
VERSION = "67"
TOXIC_SCORE = 0.9
OK_SCORE = 0.1


class ToxicWhenItSaysIdiot:
    def predict_proba(self, rows):
        assert list(rows.columns) == ["text"]
        toxic = np.array([TOXIC_SCORE if "idiot" in text else OK_SCORE for text in rows["text"]])
        return np.column_stack([1 - toxic, toxic])


@pytest.fixture
def client():
    serving.update(model=ToxicWhenItSaysIdiot(), threshold=0.5, version=VERSION)
    yield TestClient(app)
    serving.clear()


def metric(client: TestClient, name: str) -> float:
    match = re.search(rf"^{re.escape(name)} (\S+)$", client.get("/metrics").text, re.MULTILINE)
    return float(match.group(1)) if match else 0.0


def test_health_reports_served_version(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": VERSION}


def test_predict_returns_a_label_and_probability_per_comment(client):
    response = client.post("/predict", json=[INSULT, THANKS])
    assert response.status_code == 200
    assert response.json() == {
        "model_version": VERSION,
        "predictions": [{"toxic": True, "probability": TOXIC_SCORE}, {"toxic": False, "probability": OK_SCORE}],
    }


def test_the_cut_off_comes_from_the_model(client):
    strict_threshold = 0.95
    serving["threshold"] = strict_threshold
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
    toxic_count = 'toxicity_predictions_total{label="toxic"}'
    ok_count = 'toxicity_predictions_total{label="ok"}'
    request_count = 'toxicity_api_requests_total{endpoint="/predict",status="200"}'
    toxic_before = metric(client, toxic_count)
    ok_before = metric(client, ok_count)

    client.post("/predict", json=[INSULT, {"text": SECRET_TEXT}])

    assert metric(client, toxic_count) == toxic_before + 1
    assert metric(client, ok_count) == ok_before + 1
    exposed = client.get("/metrics").text
    assert request_count in exposed
    assert SECRET_TEXT not in exposed
    assert SECRET_TEXT not in capsys.readouterr().out
