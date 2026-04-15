from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from api.schemas import LoanApplicationRequest, PredictionResponse
from src.config import MODEL_NAME, MODELS_DIR, MLFLOW_TRACKING_URI
from src.data import FEATURE_COLUMNS

LOGGER = logging.getLogger("mlops.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

REQUEST_COUNT = Counter("loan_api_requests_total", "Total API requests", ["endpoint"])
PREDICTION_COUNT = Counter("loan_api_predictions_total", "Total predictions", ["prediction"])
LATENCY_SECONDS = Histogram("loan_api_latency_seconds", "Prediction latency in seconds", ["endpoint"])

MODEL = None
MODEL_VERSION = "latest"


def load_model() -> tuple[object, str]:
    tracking_uri = mlflow.get_tracking_uri() or MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)

    candidate_uri = f"models:/{MODEL_NAME}/latest"
    try:
        model = mlflow.sklearn.load_model(candidate_uri)
        LOGGER.info("Loaded model from MLflow registry: %s", candidate_uri)
        return model, "latest"
    except Exception as registry_error:
        local_model_path = MODELS_DIR / "model.joblib"
        if local_model_path.exists():
            LOGGER.warning("Falling back to local model artifact because registry load failed: %s", registry_error)
            return joblib.load(local_model_path), "local-artifact"
        raise RuntimeError("No model available from MLflow registry or local artifact") from registry_error


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, MODEL_VERSION
    MODEL, MODEL_VERSION = load_model()
    yield


app = FastAPI(
    title="Loan Approval Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_and_measure_latency(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start_time
    LATENCY_SECONDS.labels(endpoint=request.url.path).observe(elapsed)
    LOGGER.info("path=%s method=%s latency=%.4fs status=%s", request.url.path, request.method, elapsed, response.status_code)
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    REQUEST_COUNT.labels(endpoint="/health").inc()
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
async def metrics():
    REQUEST_COUNT.labels(endpoint="/metrics").inc()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
async def predict(payload: LoanApplicationRequest) -> PredictionResponse:
    REQUEST_COUNT.labels(endpoint="/predict").inc()

    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    request_data = payload.model_dump()
    LOGGER.info("prediction_input=%s", request_data)

    features = pd.DataFrame([request_data], columns=FEATURE_COLUMNS)
    start_time = time.perf_counter()

    probabilities = MODEL.predict_proba(features)
    probability = float(probabilities[0][1])
    prediction = int(probability >= 0.5)
    elapsed = time.perf_counter() - start_time
    LATENCY_SECONDS.labels(endpoint="/predict").observe(elapsed)

    approval_status = "approved" if prediction == 1 else "rejected"
    PREDICTION_COUNT.labels(prediction=approval_status).inc()

    LOGGER.info(
        "prediction_output=%s probability=%.4f latency=%.4fs model_version=%s",
        approval_status,
        probability,
        elapsed,
        MODEL_VERSION,
    )

    return PredictionResponse(
        approval_status=approval_status,
        prediction=prediction,
        probability=probability,
        model_version=MODEL_VERSION,
    )
