"""Stage 2: Exploratory Data Analysis for ULB Credit Card Fraud Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "creditcard.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def run_eda(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run exploratory data analysis and persist summary metrics to artifacts/eda.json."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Please place creditcard.csv in data/raw/creditcard.csv."
        )

    df = pd.read_csv(data_path)
    total_rows, total_cols = df.shape

    missing_counts = df.isna().sum()
    total_missing = int(missing_counts.sum())
    duplicate_rows = int(df.duplicated().sum())

    class_counts = df["Class"].value_counts().to_dict()
    legit_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_rate = round(fraud_count / total_rows * 100, 4)
    imbalance_ratio = round(legit_count / max(fraud_count, 1), 2)

    legit_df = df[df["Class"] == 0]
    fraud_df = df[df["Class"] == 1]

    def _amount_stats(sub: pd.DataFrame) -> dict[str, float]:
        return {
            "mean": round(float(sub["Amount"].mean()), 2),
            "median": round(float(sub["Amount"].median()), 2),
            "std": round(float(sub["Amount"].std()), 2),
            "min": round(float(sub["Amount"].min()), 2),
            "max": round(float(sub["Amount"].max()), 2),
            "p95": round(float(sub["Amount"].quantile(0.95)), 2),
        }

    # Hourly patterns (Time is seconds elapsed since first transaction)
    hours = (df["Time"] // 3600) % 24
    hourly_df = pd.DataFrame({"hour": hours.astype(int), "Class": df["Class"]})
    hourly_summary = (
        hourly_df.groupby("hour")["Class"]
        .agg(total="count", fraud="sum")
        .reset_index()
    )
    hourly_summary["fraud_rate_pct"] = (
        hourly_summary["fraud"] / hourly_summary["total"] * 100
    ).round(4)

    # Amount bucket distribution
    bins = [-0.01, 10, 50, 100, 500, 1000, float("inf")]
    labels = ["$0-10", "$10-50", "$50-100", "$100-500", "$500-1000", "$1000+"]
    amount_buckets = pd.cut(df["Amount"], bins=bins, labels=labels)
    bucket_df = pd.DataFrame({"bucket": amount_buckets, "Class": df["Class"]})
    bucket_summary = (
        bucket_df.groupby("bucket", observed=False)["Class"]
        .agg(total="count", fraud="sum")
        .reset_index()
    )
    bucket_summary["fraud_rate_pct"] = (
        bucket_summary["fraud"] / bucket_summary["total"].replace(0, np.nan) * 100
    ).fillna(0).round(4)

    # Correlations with Class
    corr_with_class = df.corr(numeric_only=True)["Class"].drop("Class")
    top_pos_corr = corr_with_class.sort_values(ascending=False).head(5)
    top_neg_corr = corr_with_class.sort_values(ascending=True).head(5)
    top_abs_corr = corr_with_class.reindex(
        corr_with_class.abs().sort_values(ascending=False).index
    ).head(10)

    # Feature mean shift between fraud and legitimate transactions
    feature_cols = [c for c in df.columns if c != "Class"]
    mean_shifts = []
    for col in feature_cols:
        legit_mean = float(legit_df[col].mean())
        fraud_mean = float(fraud_df[col].mean())
        mean_shifts.append(
            {
                "feature": col,
                "legit_mean": round(legit_mean, 4),
                "fraud_mean": round(fraud_mean, 4),
                "abs_diff": round(abs(fraud_mean - legit_mean), 4),
                "corr_with_class": round(float(corr_with_class[col]), 4),
            }
        )
    mean_shifts.sort(key=lambda x: abs(x["corr_with_class"]), reverse=True)

    summary: dict[str, Any] = {
        "dataset": {
            "rows": int(total_rows),
            "columns": int(total_cols),
            "features": feature_cols,
            "target": "Class",
            "missing_values": total_missing,
            "duplicate_rows": duplicate_rows,
            "time_span_hours": round(float(df["Time"].max() - df["Time"].min()) / 3600, 2),
        },
        "class_distribution": {
            "legitimate": legit_count,
            "fraudulent": fraud_count,
            "fraud_percentage": fraud_rate,
            "imbalance_ratio": imbalance_ratio,
        },
        "amount_stats": {
            "overall": _amount_stats(df),
            "legitimate": _amount_stats(legit_df),
            "fraudulent": _amount_stats(fraud_df),
        },
        "hourly_pattern": hourly_summary.to_dict(orient="records"),
        "amount_buckets": [
            {
                "bucket": str(row["bucket"]),
                "total": int(row["total"]),
                "fraud": int(row["fraud"]),
                "fraud_rate_pct": float(row["fraud_rate_pct"]),
            }
            for _, row in bucket_summary.iterrows()
        ],
        "correlations": {
            "top_positive": {k: round(float(v), 4) for k, v in top_pos_corr.items()},
            "top_negative": {k: round(float(v), 4) for k, v in top_neg_corr.items()},
            "top_absolute": [
                {"feature": k, "correlation": round(float(v), 4)}
                for k, v in top_abs_corr.items()
            ],
        },
        "top_feature_shifts": mean_shifts[:12],
        "key_patterns": [
            f"Severe class imbalance: {fraud_count:,} fraud cases out of {total_rows:,} transactions ({fraud_rate}%), a {imbalance_ratio}:1 ratio.",
            f"Fraudulent transactions have a lower median amount (${fraud_df['Amount'].median():.2f}) than legitimate ones (${legit_df['Amount'].median():.2f}), though mean fraud amount (${fraud_df['Amount'].mean():.2f}) is higher due to high-value outliers.",
            f"Strongest negative correlations with Class are V17 ({corr_with_class['V17']:.3f}), V14 ({corr_with_class['V14']:.3f}), and V12 ({corr_with_class['V12']:.3f}); strongest positive correlations are V11 ({corr_with_class['V11']:.3f}) and V4 ({corr_with_class['V4']:.3f}).",
            f"Dataset contains {duplicate_rows:,} exact duplicate rows (investigated during preprocessing for potential train/test leakage) and {total_missing} missing values.",
        ],
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "eda.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_eda()
    print("=== FraudGuard AI: Stage 2 EDA Summary ===")
    print(f"Rows: {result['dataset']['rows']:,} | Cols: {result['dataset']['columns']}")
    print(f"Missing: {result['dataset']['missing_values']} | Duplicates: {result['dataset']['duplicate_rows']:,}")
    print(
        f"Legitimate: {result['class_distribution']['legitimate']:,} | "
        f"Fraud: {result['class_distribution']['fraudulent']:,} "
        f"({result['class_distribution']['fraud_percentage']}%)"
    )
    print("Top absolute correlations with Class:")
    for item in result["correlations"]["top_absolute"][:6]:
        print(f"  {item['feature']}: {item['correlation']}")
    print(f"Saved EDA report to {ARTIFACTS_DIR / 'eda.json'}")
