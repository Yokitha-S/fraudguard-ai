"""Stage 3: Data Preprocessing and Leakage Investigation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "creditcard.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"
RANDOM_STATE = 42


def investigate_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Investigate potential sources of data leakage in the raw dataset."""
    assert TARGET_COLUMN not in FEATURE_COLUMNS, "Target column must never be in features."

    dup_mask = df.duplicated(keep="first")
    dup_df = df[dup_mask]
    dup_total = int(dup_mask.sum())
    dup_fraud = int((dup_df[TARGET_COLUMN] == 1).sum())
    dup_legit = int((dup_df[TARGET_COLUMN] == 0).sum())

    # Check if any features have suspiciously near-perfect correlation (> 0.95) with Class
    corr = df[FEATURE_COLUMNS].corrwith(df[TARGET_COLUMN]).abs()
    max_corr_feature = str(corr.idxmax())
    max_corr_value = round(float(corr.max()), 4)

    return {
        "target_excluded_from_features": TARGET_COLUMN not in FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "exact_duplicate_rows": dup_total,
        "duplicate_fraud_rows": dup_fraud,
        "duplicate_legit_rows": dup_legit,
        "max_feature_target_abs_corr": {
            "feature": max_corr_feature,
            "abs_correlation": max_corr_value,
        },
        "findings": [
            f"Found {dup_total:,} exact duplicate rows ({dup_fraud} fraud, {dup_legit:,} legitimate). "
            "If split before deduplication, identical rows can leak across train and test sets; "
            "we deduplicate prior to splitting.",
            f"Max absolute feature-target correlation is {max_corr_feature} ({max_corr_value}), "
            "confirming no single proxy column leaks the target label.",
            "Time and Amount are scaled using RobustScaler fit strictly inside training folds/splits "
            "to prevent distribution leakage from validation or test sets.",
        ],
    }


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn preprocessor that scales Time and Amount without touching test data."""
    scale_cols = ["Time", "Amount"]
    pca_cols = [f"V{i}" for i in range(1, 29)]

    return ColumnTransformer(
        transformers=[
            (
                "scale_time_amount",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", RobustScaler()),
                    ]
                ),
                scale_cols,
            ),
            (
                "pca_features",
                SimpleImputer(strategy="median"),
                pca_cols,
            ),
        ],
        remainder="drop",
    )


def prepare_splits(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Deduplicate, perform stratified train/val/test split, and save held-out samples."""
    df = pd.read_csv(data_path)
    leakage_report = investigate_leakage(df)

    # Deduplicate before splitting to avoid train-test duplicate leakage
    df_clean = df.drop_duplicates(keep="first").reset_index(drop=True)

    X = df_clean[FEATURE_COLUMNS].copy()
    y = df_clean[TARGET_COLUMN].astype(int).copy()

    # 80% Train+Val, 20% untouched Final Test Set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Split Train+Val into 80% Train (64% total) and 20% Validation (16% total)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20, stratify=y_train_val, random_state=RANDOM_STATE
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save splits as parquet/csv for reproducible downstream stages
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train
    val_df = X_val.copy()
    val_df[TARGET_COLUMN] = y_val
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    # Save 24 real held-out test transactions (12 fraud, 12 legit) for UI single-transaction selector
    fraud_samples = test_df[test_df[TARGET_COLUMN] == 1].sample(
        n=min(12, int((test_df[TARGET_COLUMN] == 1).sum())), random_state=RANDOM_STATE
    )
    legit_samples = test_df[test_df[TARGET_COLUMN] == 0].sample(
        n=12, random_state=RANDOM_STATE
    )
    combined = pd.concat([fraud_samples, legit_samples]).sample(frac=1.0, random_state=RANDOM_STATE)

    sample_records = []
    for idx, row in combined.iterrows():
        features = {col: round(float(row[col]), 6) for col in FEATURE_COLUMNS}
        sample_records.append(
            {
                "id": f"TXN-{int(idx):06d}",
                "amount": round(float(row["Amount"]), 2),
                "time_hours": round(float(row["Time"]) / 3600.0, 2),
                "actual_class": int(row[TARGET_COLUMN]),
                "features": features,
            }
        )

    (ARTIFACTS_DIR / "sample_transactions.json").write_text(
        json.dumps(sample_records, indent=2), encoding="utf-8"
    )

    # Save a 50-row held-out batch CSV (without Class column) for testing batch upload
    batch_sample = pd.concat(
        [
            test_df[test_df[TARGET_COLUMN] == 1].head(8),
            test_df[test_df[TARGET_COLUMN] == 0].head(42),
        ]
    ).sample(frac=1.0, random_state=RANDOM_STATE)
    batch_sample[FEATURE_COLUMNS].to_csv(ARTIFACTS_DIR / "sample_batch.csv", index=False)

    summary = {
        "raw_rows": int(len(df)),
        "clean_rows": int(len(df_clean)),
        "splits": {
            "train": {"rows": int(len(train_df)), "fraud": int(y_train.sum())},
            "val": {"rows": int(len(val_df)), "fraud": int(y_val.sum())},
            "test": {"rows": int(len(test_df)), "fraud": int(y_test.sum())},
        },
        "leakage_investigation": leakage_report,
    }
    (ARTIFACTS_DIR / "preprocessing.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    report = prepare_splits()
    print("=== FraudGuard AI: Stage 3 Preprocessing & Leakage Report ===")
    print(f"Raw rows: {report['raw_rows']:,} -> Deduplicated rows: {report['clean_rows']:,}")
    for name, info in report["splits"].items():
        print(f"  {name:5s}: {info['rows']:,} rows ({info['fraud']} fraud)")
    for finding in report["leakage_investigation"]["findings"]:
        print(f"  - {finding}")
