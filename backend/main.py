"""FastAPI backend for FraudGuard AI."""

from __future__ import annotations

import io
import os
import threading
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.predictor import FraudPredictorService
from backend.schemas import (
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    TransactionInput,
)

app = FastAPI(
    title="FraudGuard AI API",
    description="Intelligent Credit Card Fraud Detection & Three-Tier Decision Policy API",
    version="1.0.0",
)

allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in allowed_origins_raw.split(",") if o.strip()]
if "*" in allowed_origins:
    allowed_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


_service_lock = threading.Lock()
_service_instance: FraudPredictorService | None = None


def get_service() -> FraudPredictorService:
    global _service_instance
    if _service_instance is None:
        with _service_lock:
            if _service_instance is None:
                _service_instance = FraudPredictorService()
    return _service_instance


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "FraudGuard AI API", "status": "ok", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    svc = get_service()
    return HealthResponse(
        status="ok",
        model_loaded=svc.model is not None,
        best_model=svc.best_model_name,
        thresholds={"t_review": svc.t_review, "t_block": svc.t_block},
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: TransactionInput,
    transaction_id: str | None = Query(default=None),
) -> PredictionResponse:
    svc = get_service()
    result = svc.predict_single(payload.model_dump(), transaction_id=transaction_id)
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(file: UploadFile = File(...)) -> BatchPredictionResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV file exceeds 15 MB limit.")

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    # Drop Class if user accidentally included it in a batch CSV, so target never leaks into inference
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])

    svc = get_service()
    try:
        result = svc.predict_batch(df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return BatchPredictionResponse(**result)


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    svc = get_service()
    return {
        "metrics": svc.metrics,
        "policy": svc.policy,
    }


@app.get("/model-info")
def get_model_info() -> dict[str, Any]:
    svc = get_service()
    best_entry = next(
        (m for m in svc.metrics["models"] if m["model_name"] == svc.best_model_name),
        None,
    )
    return {
        "best_model": svc.best_model_name,
        "best_params": best_entry["best_params"] if best_entry else None,
        "selection_criterion": svc.metrics["selection_criterion"],
        "why_not_accuracy": svc.metrics["why_not_accuracy"],
        "thresholds": svc.policy["thresholds"],
        "decision_rules": svc.policy["rules"],
        "optimization_rationale": svc.policy["optimization_rationale"],
        "feature_count": svc.eda["dataset"]["columns"] - 1,
        "features": svc.eda["dataset"]["features"],
    }


@app.get("/eda")
def get_eda() -> dict[str, Any]:
    return get_service().eda


@app.get("/sample-transactions")
def get_sample_transactions() -> list[dict[str, Any]]:
    return get_service().sample_transactions
