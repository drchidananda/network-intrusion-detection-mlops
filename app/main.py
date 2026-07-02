"""FastAPI service that serves the NSL-KDD network-intrusion classifier."""
import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    NetworkConnection,
    PredictionResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("intrusion-api")

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "model" / "pipeline.joblib"
METRICS_PATH = REPO_ROOT / "model" / "metrics.json"
LOG_DIR = REPO_ROOT / "logs"
PREDICTION_LOG_PATH = LOG_DIR / "prediction_log.csv"

MODEL_VERSION = "rf-nsl-kdd-1.0.0"

app = FastAPI(
    title="Network Intrusion Detection API",
    description=(
        "Predicts whether a network connection record is 'normal' or an "
        "'attack', using a RandomForest classifier trained on NSL-KDD."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline = None
_train_metrics = {}


@app.on_event("startup")
def load_model() -> None:
    global _pipeline, _train_metrics
    if not MODEL_PATH.exists():
        logger.error("Model file not found at %s", MODEL_PATH)
        return
    _pipeline = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        _train_metrics = json.loads(METRICS_PATH.read_text())
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Model loaded from %s", MODEL_PATH)


def _predict_df(df: pd.DataFrame) -> tuple[list[str], list[float]]:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    preds = _pipeline.predict(df)
    classes = list(_pipeline.classes_)
    attack_idx = classes.index("attack")
    probas = _pipeline.predict_proba(df)[:, attack_idx]
    return preds.tolist(), probas.tolist()


def _log_predictions(df: pd.DataFrame, preds: list[str], probas: list[float]) -> None:
    """Append served requests + predictions to a CSV log (used later for drift monitoring)."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        out = df.copy()
        out["prediction"] = preds
        out["attack_probability"] = probas
        out["served_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_header = not PREDICTION_LOG_PATH.exists()
        out.to_csv(PREDICTION_LOG_PATH, mode="a", header=write_header, index=False)
    except Exception:  # noqa: BLE001 - logging must never break a prediction request
        logger.exception("Failed to write prediction log")


@app.get("/", include_in_schema=False)
def root():
    return {
        "service": "network-intrusion-detection-api",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if _pipeline is not None else "model_not_loaded",
        model_loaded=_pipeline is not None,
        model_version=MODEL_VERSION,
    )


@app.get("/model/info")
def model_info():
    if not _train_metrics:
        raise HTTPException(status_code=404, detail="Training metrics not found")
    return {
        "model_version": MODEL_VERSION,
        "trained_at_utc": _train_metrics.get("trained_at_utc"),
        "test_accuracy": _train_metrics.get("accuracy"),
        "test_roc_auc": _train_metrics.get("roc_auc"),
        "test_precision_attack": _train_metrics.get("precision_attack"),
        "test_recall_attack": _train_metrics.get("recall_attack"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(connection: NetworkConnection) -> PredictionResponse:
    df = pd.DataFrame([connection.model_dump()])
    preds, probas = _predict_df(df)
    _log_predictions(df, preds, probas)
    return PredictionResponse(
        prediction=preds[0],
        attack_probability=round(probas[0], 6),
        model_version=MODEL_VERSION,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    if not request.connections:
        raise HTTPException(status_code=400, detail="connections list is empty")
    df = pd.DataFrame([c.model_dump() for c in request.connections])
    preds, probas = _predict_df(df)
    _log_predictions(df, preds, probas)
    results = [
        PredictionResponse(
            prediction=p, attack_probability=round(prob, 6), model_version=MODEL_VERSION
        )
        for p, prob in zip(preds, probas)
    ]
    return BatchPredictionResponse(predictions=results)
