"""Stage 5: Optimize Three-Tier Fraud Decision Policy (APPROVE / REVIEW / BLOCK)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def classify_probability(prob: float, t_review: float, t_block: float) -> str:
    """Map a predicted fraud probability to APPROVE, REVIEW, or BLOCK."""
    if prob >= t_block:
        return "BLOCK"
    if prob >= t_review:
        return "REVIEW"
    return "APPROVE"


def _evaluate_policy(
    y_true: np.ndarray, y_prob: np.ndarray, t_review: float, t_block: float
) -> dict[str, Any]:
    """Evaluate decision counts and fraud capture rates for a (t_review, t_block) pair."""
    n_total = int(len(y_true))
    n_fraud = int((y_true == 1).sum())
    n_legit = int((y_true == 0).sum())

    approve_mask = y_prob < t_review
    review_mask = (y_prob >= t_review) & (y_prob < t_block)
    block_mask = y_prob >= t_block

    def _bucket(mask: np.ndarray) -> dict[str, Any]:
        count = int(mask.sum())
        fraud_in_bucket = int((y_true[mask] == 1).sum())
        legit_in_bucket = int((y_true[mask] == 0).sum())
        return {
            "count": count,
            "pct_of_total": round(count / max(n_total, 1) * 100, 3),
            "fraud_count": fraud_in_bucket,
            "legit_count": legit_in_bucket,
        }

    approve_stats = _bucket(approve_mask)
    review_stats = _bucket(review_mask)
    block_stats = _bucket(block_mask)

    caught_fraud = review_stats["fraud_count"] + block_stats["fraud_count"]
    total_fraud_capture_rate = round(caught_fraud / max(n_fraud, 1), 4)
    block_precision = round(
        block_stats["fraud_count"] / max(block_stats["count"], 1), 4
    )
    false_block_rate = round(block_stats["legit_count"] / max(n_legit, 1), 6)
    review_queue_rate = round(review_stats["count"] / max(n_total, 1), 5)

    return {
        "total_transactions": n_total,
        "total_fraud": n_fraud,
        "total_legit": n_legit,
        "approve": approve_stats,
        "review": review_stats,
        "block": block_stats,
        "fraud_capture_rate_review_plus_block": total_fraud_capture_rate,
        "block_precision": block_precision,
        "false_positive_block_rate": false_block_rate,
        "review_queue_rate": review_queue_rate,
    }


def optimize_policy() -> dict[str, Any]:
    """Optimize (t_review, t_block) strictly on validation predictions, then report on test set."""
    val_npz = np.load(ARTIFACTS_DIR / "val_predictions.npz")
    y_val = val_npz["y_val"]
    val_prob = val_npz["y_prob"]

    # Grid search thresholds on validation set
    grid = np.round(np.linspace(0.05, 0.98, 187), 4)

    # 1. Choose t_block: lowest threshold achieving >= 0.92 precision on auto-blocked transactions
    #    (minimizes customer friction from false blocks while catching high-confidence fraud).
    best_t_block = 0.90
    for t in grid:
        mask = val_prob >= t
        if mask.sum() == 0:
            continue
        prec = float((y_val[mask] == 1).sum() / mask.sum())
        if prec >= 0.92:
            best_t_block = float(t)
            break

    # 2. Choose t_review: lowest threshold below t_block that keeps review queue <= 0.5% of traffic
    #    while maximizing fraud capture rate (recall).
    best_t_review = min(0.25, round(best_t_block - 0.15, 4))
    best_capture = -1.0
    for t in grid:
        if t >= best_t_block - 0.05:
            break
        review_mask = (val_prob >= t) & (val_prob < best_t_block)
        queue_rate = float(review_mask.sum() / len(y_val))
        if queue_rate <= 0.005:  # <= 0.5% manual review queue
            caught = int((y_val[val_prob >= t] == 1).sum())
            if caught > best_capture:
                best_capture = caught
                best_t_review = float(t)

    val_eval = _evaluate_policy(y_val, val_prob, best_t_review, best_t_block)

    # Apply the frozen policy ONCE to the untouched final test set
    best_model = joblib.load(ARTIFACTS_DIR / "best_model.joblib")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].to_numpy()
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_eval = _evaluate_policy(y_test, test_prob, best_t_review, best_t_block)

    policy_payload: dict[str, Any] = {
        "thresholds": {
            "t_review": round(best_t_review, 4),
            "t_block": round(best_t_block, 4),
        },
        "rules": {
            "APPROVE": f"fraud_probability < {best_t_review:.4f}",
            "REVIEW": f"{best_t_review:.4f} <= fraud_probability < {best_t_block:.4f}",
            "BLOCK": f"fraud_probability >= {best_t_block:.4f}",
        },
        "optimization_rationale": {
            "t_block_criterion": "Lowest validation threshold achieving >= 92% precision on auto-blocked transactions.",
            "t_review_criterion": "Lowest validation threshold maximizing fraud capture while keeping manual review queue <= 0.5% of transactions.",
            "tradeoffs": (
                "Lowering t_review catches more fraud (fewer False Negatives / lower fraud loss) "
                "at the cost of sending more legitimate transactions to manual review. "
                "Raising t_block reduces False Positive blocks (less customer friction and declined legitimate cards) "
                "by routing borderline cases to REVIEW instead of an immediate hard block."
            ),
        },
        "validation_policy_evaluation": val_eval,
        "test_policy_evaluation": test_eval,
    }

    (ARTIFACTS_DIR / "policy.json").write_text(
        json.dumps(policy_payload, indent=2), encoding="utf-8"
    )
    return policy_payload


if __name__ == "__main__":
    policy = optimize_policy()
    print("=== FraudGuard AI: Stage 5 Decision Policy ===")
    print(f"Optimized Thresholds -> t_review: {policy['thresholds']['t_review']}, t_block: {policy['thresholds']['t_block']}")
    te = policy["test_policy_evaluation"]
    print(
        f"Test Set Outcomes (N={te['total_transactions']:,}, Fraud={te['total_fraud']}): "
        f"APPROVE={te['approve']['count']:,} ({te['approve']['fraud_count']} fraud missed), "
        f"REVIEW={te['review']['count']:,} ({te['review']['fraud_count']} fraud), "
        f"BLOCK={te['block']['count']:,} ({te['block']['fraud_count']} fraud)"
    )
    print(
        f"Total Fraud Capture (REVIEW + BLOCK): {te['fraud_capture_rate_review_plus_block']*100:.2f}% | "
        f"BLOCK Precision: {te['block_precision']*100:.2f}%"
    )
