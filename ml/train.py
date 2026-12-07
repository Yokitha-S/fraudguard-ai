"""Stage 4: Train, Tune, and Compare Four ML Models for Fraud Detection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessor

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RANDOM_STATE = 42


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute binary classification metrics for imbalanced fraud detection."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "threshold": threshold,
    }


def _build_candidates(scale_pos_weight: float) -> dict[str, list[tuple[str, Any]]]:
    """Return candidate hyperparameter configs for each of the four model families."""
    return {
        "Logistic Regression": [
            (
                "C=0.1",
                LogisticRegression(
                    C=0.1, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                ),
            ),
            (
                "C=1.0",
                LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                ),
            ),
        ],
        "Random Forest": [
            (
                "n=100,depth=10",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "n=150,depth=14",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=14,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ],
        "Gradient Boosting": [
            (
                "lr=0.05,depth=5",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=5,
                    max_iter=150,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "lr=0.1,depth=6",
                HistGradientBoostingClassifier(
                    learning_rate=0.1,
                    max_depth=6,
                    max_iter=150,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ],
        "XGBoost": [
            (
                "lr=0.05,depth=4",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    eval_metric="aucpr",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "lr=0.1,depth=5",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    eval_metric="aucpr",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ],
    }


def train_and_compare() -> dict[str, Any]:
    """Train four model families with stratified CV, compare on validation, and evaluate winner on test."""
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy()
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN].to_numpy()
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].to_numpy()

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / max(pos_count, 1), 2)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    candidates = _build_candidates(scale_pos_weight)

    model_results: list[dict[str, Any]] = []
    best_overall_name = ""
    best_overall_pipeline: Pipeline | None = None
    best_overall_pr_auc = -1.0

    for model_name, configs in candidates.items():
        best_cfg_name = ""
        best_cfg_pipeline: Pipeline | None = None
        best_cfg_cv_pr_auc = -1.0
        best_cfg_cv_summary: dict[str, float] = {}

        t0 = time.perf_counter()
        for cfg_name, estimator in configs:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("classifier", estimator),
                ]
            )
            cv_scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
                n_jobs=1,
            )
            mean_pr_auc = float(np.mean(cv_scores["test_pr_auc"]))
            if mean_pr_auc > best_cfg_cv_pr_auc:
                best_cfg_cv_pr_auc = mean_pr_auc
                best_cfg_name = cfg_name
                best_cfg_pipeline = pipe
                best_cfg_cv_summary = {
                    "cv_pr_auc": round(mean_pr_auc, 4),
                    "cv_roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                    "cv_f1": round(float(np.mean(cv_scores["test_f1"])), 4),
                }

        assert best_cfg_pipeline is not None
        best_cfg_pipeline.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - t0, 2)

        val_prob = best_cfg_pipeline.predict_proba(X_val)[:, 1]
        val_metrics = compute_metrics(y_val, val_prob, threshold=0.5)

        entry = {
            "model_name": model_name,
            "best_params": best_cfg_name,
            "training_seconds": elapsed,
            "cv_metrics": best_cfg_cv_summary,
            "validation_metrics": val_metrics,
        }
        model_results.append(entry)

        if val_metrics["pr_auc"] > best_overall_pr_auc:
            best_overall_pr_auc = val_metrics["pr_auc"]
            best_overall_name = model_name
            best_overall_pipeline = best_cfg_pipeline

    assert best_overall_pipeline is not None

    # Save best model pipeline
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / "best_model.joblib"
    joblib.dump(best_overall_pipeline, model_path)

    # Save validation predictions of the winning model for Stage 5 threshold optimization
    best_val_prob = best_overall_pipeline.predict_proba(X_val)[:, 1]
    np.savez_compressed(
        ARTIFACTS_DIR / "val_predictions.npz",
        y_val=y_val,
        y_prob=best_val_prob,
    )

    # Evaluate winning model ONCE on untouched final test set (default 0.5 threshold; Stage 5 adds policy)
    test_prob = best_overall_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob, threshold=0.5)

    # Compute feature importance from winning model
    clf = best_overall_pipeline.named_steps["classifier"]
    feature_names_out = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        importances = np.zeros(len(feature_names_out))

    total_imp = float(np.sum(importances)) or 1.0
    feature_importance = sorted(
        [
            {"feature": name, "importance": round(float(val / total_imp), 5)}
            for name, val in zip(feature_names_out, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    metrics_payload: dict[str, Any] = {
        "selection_criterion": "Validation PR-AUC (Average Precision)",
        "why_not_accuracy": (
            "With only ~0.17% fraudulent transactions, a naive classifier predicting all-legitimate "
            "achieves 99.83% accuracy while catching 0% of fraud. PR-AUC, Recall, and Precision "
            "measure how well the model isolates rare fraud cases without overwhelming analysts with false alarms."
        ),
        "best_model": best_overall_name,
        "models": model_results,
        "final_test_evaluation_default_threshold": test_metrics,
        "feature_importance": feature_importance,
    }

    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return metrics_payload


if __name__ == "__main__":
    summary = train_and_compare()
    print("=== FraudGuard AI: Stage 4 Model Comparison (Validation Set) ===")
    for m in summary["models"]:
        vm = m["validation_metrics"]
        print(
            f"{m['model_name']:20s} | PR-AUC: {vm['pr_auc']:.4f} | ROC-AUC: {vm['roc_auc']:.4f} | "
            f"Prec: {vm['precision']:.4f} | Rec: {vm['recall']:.4f} | F1: {vm['f1_score']:.4f} "
            f"({m['training_seconds']}s)"
        )
    print(f"\nSelected Best Model: {summary['best_model']}")
    tm = summary["final_test_evaluation_default_threshold"]
    print(
        f"Untouched Test Set (@0.50): PR-AUC={tm['pr_auc']:.4f}, ROC-AUC={tm['roc_auc']:.4f}, "
        f"Prec={tm['precision']:.4f}, Rec={tm['recall']:.4f}, F1={tm['f1_score']:.4f}"
    )
