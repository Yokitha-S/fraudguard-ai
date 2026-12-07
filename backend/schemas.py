"""Pydantic schemas for FraudGuard AI FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TransactionInput(BaseModel):
    """Input schema for a single credit card transaction (Class excluded)."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., description="Seconds elapsed since first transaction in dataset")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Transaction amount")


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float
    direction: Literal["increases_risk", "decreases_risk"]
    method: str


class PredictionResponse(BaseModel):
    transaction_id: str | None = None
    fraud_probability: float
    risk_percentage: float
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    reason: str
    top_contributors: list[FeatureContribution]


class BatchPredictionItem(BaseModel):
    row_index: int
    amount: float
    time_hours: float
    fraud_probability: float
    risk_percentage: float
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]


class BatchPredictionResponse(BaseModel):
    total_processed: int
    summary: dict[str, int]
    average_fraud_probability: float
    predictions: list[BatchPredictionItem]
    truncated: bool = False


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    best_model: str
    thresholds: dict[str, float]
