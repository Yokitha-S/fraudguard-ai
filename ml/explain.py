"""Per-transaction model explainability (native TreeSHAP for XGBoost + linear/tree fallbacks)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline

from ml.preprocess import FEATURE_COLUMNS

TRANSFORMED_FEATURE_NAMES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


def explain_transaction(
    pipeline: Pipeline,
    transaction_df: pd.DataFrame,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Compute top contributing features for a single-row transaction DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(transaction_df[FEATURE_COLUMNS])
    row_vec = np.asarray(X_transformed[0], dtype=float)

    contributions: np.ndarray | None = None
    method = "feature_attribution"

    if isinstance(clf, xgb.XGBClassifier):
        booster = clf.get_booster()
        dmat = xgb.DMatrix(X_transformed, feature_names=TRANSFORMED_FEATURE_NAMES)
        # pred_contribs=True returns exact TreeSHAP values; last column is bias term
        shap_vals = booster.predict(dmat, pred_contribs=True)
        contributions = shap_vals[0, :-1]
        method = "treeshap_exact"
    elif hasattr(clf, "coef_"):
        contributions = clf.coef_[0] * row_vec
        method = "linear_log_odds"
    elif hasattr(clf, "feature_importances_"):
        # Signed impact approximation using standardized feature magnitude * global importance
        contributions = clf.feature_importances_ * np.sign(row_vec) * np.minimum(np.abs(row_vec), 5.0)
        method = "importance_weighted_deviation"

    if contributions is None:
        return []

    raw_row = transaction_df[FEATURE_COLUMNS].iloc[0]
    items = []
    for idx, feat_name in enumerate(TRANSFORMED_FEATURE_NAMES):
        contrib = float(contributions[idx])
        items.append(
            {
                "feature": feat_name,
                "value": round(float(raw_row[feat_name]), 4),
                "contribution": round(contrib, 4),
                "direction": "increases_risk" if contrib > 0 else "decreases_risk",
                "method": method,
            }
        )

    items.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return items[:top_k]
