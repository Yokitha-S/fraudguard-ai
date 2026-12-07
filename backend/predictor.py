"""Model loading, inference, decision policy, and explainability service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.explain import explain_transaction
from ml.policy import classify_probability
from ml.preprocess import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


class FraudPredictorService:
    """Loads frozen ML artifacts and serves single/batch fraud predictions."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.model = joblib.load(artifacts_dir / "best_model.joblib")
        self.metrics: dict[str, Any] = json.loads(
            (artifacts_dir / "metrics.json").read_text(encoding="utf-8")
        )
        self.policy: dict[str, Any] = json.loads(
            (artifacts_dir / "policy.json").read_text(encoding="utf-8")
        )
        self.eda: dict[str, Any] = json.loads(
            (artifacts_dir / "eda.json").read_text(encoding="utf-8")
        )
        self.sample_transactions: list[dict[str, Any]] = json.loads(
            (artifacts_dir / "sample_transactions.json").read_text(encoding="utf-8")
        )
        self.t_review = float(self.policy["thresholds"]["t_review"])
        self.t_block = float(self.policy["thresholds"]["t_block"])
        self.best_model_name = str(self.metrics["best_model"])

    def _risk_level(self, decision: str) -> str:
        if decision == "BLOCK":
            return "HIGH"
        if decision == "REVIEW":
            return "MEDIUM"
        return "LOW"

    def _build_reason(
        self, decision: str, prob: float, contributors: list[dict[str, Any]]
    ) -> str:
        top_names = ", ".join(c["feature"] for c in contributors[:3])
        pct = prob * 100
        if decision == "BLOCK":
            return (
                f"High fraud probability ({pct:.2f}% >= {self.t_block*100:.1f}% block threshold). "
                f"Primary risk drivers: {top_names}."
            )
        if decision == "REVIEW":
            return (
                f"Elevated fraud probability ({pct:.2f}%, between {self.t_review*100:.1f}% and "
                f"{self.t_block*100:.1f}%). Routed for manual verification; key signals: {top_names}."
            )
        return (
            f"Low fraud probability ({pct:.2f}% < {self.t_review*100:.1f}% review threshold). "
            f"Transaction approved; top influencing features: {top_names}."
        )

    def predict_single(
        self, features: dict[str, float], transaction_id: str | None = None
    ) -> dict[str, Any]:
        df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        prob = float(self.model.predict_proba(df)[0, 1])
        decision = classify_probability(prob, self.t_review, self.t_block)
        contributors = explain_transaction(self.model, df, top_k=6)

        return {
            "transaction_id": transaction_id,
            "fraud_probability": round(prob, 6),
            "risk_percentage": round(prob * 100, 2),
            "decision": decision,
            "risk_level": self._risk_level(decision),
            "reason": self._build_reason(decision, prob, contributors),
            "top_contributors": contributors,
        }

    def predict_batch(self, df: pd.DataFrame, max_rows_returned: int = 500) -> dict[str, Any]:
        missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {', '.join(missing_cols)}")

        if len(df) == 0:
            raise ValueError("Uploaded CSV contains zero rows.")

        X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
        if X.isna().any().any():
            bad_cols = X.columns[X.isna().any()].tolist()
            raise ValueError(
                f"Non-numeric or missing values found in columns: {', '.join(bad_cols)}"
            )

        probs = self.model.predict_proba(X)[:, 1]

        counts = {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0}
        items = []
        for idx, prob in enumerate(probs):
            p = float(prob)
            decision = classify_probability(p, self.t_review, self.t_block)
            counts[decision] += 1
            if idx < max_rows_returned:
                items.append(
                    {
                        "row_index": idx,
                        "amount": round(float(X.iloc[idx]["Amount"]), 2),
                        "time_hours": round(float(X.iloc[idx]["Time"]) / 3600.0, 2),
                        "fraud_probability": round(p, 6),
                        "risk_percentage": round(p * 100, 2),
                        "decision": decision,
                        "risk_level": self._risk_level(decision),
                    }
                )

        return {
            "total_processed": int(len(probs)),
            "summary": counts,
            "average_fraud_probability": round(float(probs.mean()), 6),
            "predictions": items,
            "truncated": len(probs) > max_rows_returned,
        }
