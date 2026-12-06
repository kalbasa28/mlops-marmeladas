import os
import sys
import time
from contextlib import asynccontextmanager

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, Request, Response
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, conlist

# The registry alias, or a folder with an exported model (the CI end-to-end test has no registry)
MODEL_URI = os.environ.get("MODEL_URI", "models:/toxicity@champion")
MAX_COMMENTS = 64
MAX_TEXT_LENGTH = 10_000

REQUESTS = Counter("toxicity_api_requests_total", "HTTP requests", ["endpoint", "status"])
DURATION = Histogram(
    "toxicity_api_request_duration_seconds",
    "HTTP request duration",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter("toxicity_predictions_total", "Predicted comments", ["label"])
TEXT_LENGTH = Histogram(
    "toxicity_text_length_chars",
    "Length of the received comments",
    buckets=(25, 50, 100, 200, 400, 800, 1600, 3200),
)
PROBABILITY = Histogram(
    "toxicity_probability",
    "Predicted probability of toxic",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
)
MODEL_INFO = Gauge("toxicity_model_info", "Served model version", ["version"])


class Comment(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


class Prediction(BaseModel):
    toxic: bool
    probability: float


class Predictions(BaseModel):
    model_version: str
    predictions: list[Prediction]


serving = {}


# The alias becomes a fixed version, so a pod serves one model until it is replaced
def resolve(uri: str) -> tuple[str, str]:
    if uri.startswith("models:/") and "@" in uri:
        name, alias = uri.removeprefix("models:/").split("@", 1)
        # The registry gives the version as a number or as text, depending on its backend
        version = str(MlflowClient().get_model_version_by_alias(name, alias).version)
        return f"models:/{name}/{version}", version
    return uri, "local"


# MLflow may still be starting when the API starts: try again instead of crashing at once
def load(uri: str, attempts: int, delay: float) -> None:
    for attempt in range(1, attempts + 1):
        try:
            pinned, version = resolve(uri)
            model = mlflow.sklearn.load_model(pinned)
            serving.update(model=model, threshold=float(model[-1].threshold), version=version)
            print(f"Loaded {pinned}", flush=True)
            return
        except Exception as exc:
            print(f"Model load failed ({attempt}/{attempts}): {exc}", flush=True)
            time.sleep(delay)
    sys.exit(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load(MODEL_URI, int(os.environ.get("LOAD_ATTEMPTS", "30")), float(os.environ.get("LOAD_DELAY", "5")))
    MODEL_INFO.labels(serving["version"]).set(1)
    yield
    serving.clear()


app = FastAPI(title="Toxicity API", lifespan=lifespan)


# Every request is counted and timed under its route, unknown paths under "other"
@app.middleware("http")
async def observe(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        endpoint = route.path if route else "other"
        REQUESTS.labels(endpoint, str(status)).inc()
        DURATION.labels(endpoint).observe(time.perf_counter() - start)


@app.get("/livez")
def livez() -> dict:
    return {"status": "alive"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": serving["version"]}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(comments: conlist(Comment, min_length=1, max_length=MAX_COMMENTS)) -> Predictions:
    texts = [comment.text for comment in comments]
    # One model call: the cut-off chosen in training is applied here, as predict() would do
    probabilities = serving["model"].predict_proba(pd.DataFrame({"text": texts}))[:, 1]

    predictions = []
    for text, probability in zip(texts, probabilities, strict=True):
        toxic = bool(probability >= serving["threshold"])
        # Only lengths and probabilities are kept, never the text
        TEXT_LENGTH.observe(len(text))
        PROBABILITY.observe(probability)
        PREDICTIONS.labels("toxic" if toxic else "ok").inc()
        predictions.append(Prediction(toxic=toxic, probability=round(float(probability), 4)))
    return Predictions(model_version=serving["version"], predictions=predictions)
