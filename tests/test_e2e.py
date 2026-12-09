import os
import re
import time

import httpx2
import pytest

API_URL = os.environ.get("API_URL", "")
COMMENTS = [{"text": "What a stupid idiot you are."}, {"text": "Thanks, this article was very helpful."}]

pytestmark = pytest.mark.skipif(
    not API_URL, reason="set API_URL to a running API (e.g - http://127.0.0.1:8000 for localhost)"
)


@pytest.fixture(scope="module")
def api():
    startup_seconds = 120
    poll_seconds = 2
    with httpx2.Client(base_url=API_URL, timeout=10) as client:
        deadline = time.time() + startup_seconds
        while time.time() < deadline:
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx2.TransportError:
                pass
            time.sleep(poll_seconds)
        yield client


def predicted(api: httpx2.Client) -> float:
    lines = re.findall(r"^toxicity_predictions_total\{.*\} (\S+)$", api.get("/metrics").text, re.MULTILINE)
    return sum(float(value) for value in lines)


def test_health_names_the_served_model(api):
    body = api.get("/health").json()
    assert body["status"] == "ok" and body["model_version"]


def test_predict_flags_the_insult_and_not_the_thanks(api):
    insult, thanks = api.post("/predict", json=COMMENTS).json()["predictions"]
    assert insult["toxic"] and not thanks["toxic"]
    assert insult["probability"] > thanks["probability"]


def test_empty_request_is_refused(api):
    assert api.post("/predict", json=[]).status_code == 422


def test_metrics_count_every_prediction(api):
    before = predicted(api)
    api.post("/predict", json=COMMENTS)
    assert predicted(api) == before + len(COMMENTS)
