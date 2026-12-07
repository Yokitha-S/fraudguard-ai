"""Automated tests for FraudGuard AI FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)
ROOT_DIR = Path(__file__).resolve().parent.parent


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert "t_review" in data["thresholds"]
    assert "t_block" in data["thresholds"]


def test_model_info_and_metrics() -> None:
    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert info["best_model"] in {
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
        "XGBoost",
    }
    assert info["feature_count"] == 30

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    mdata = metrics_resp.json()
    assert len(mdata["metrics"]["models"]) == 4


def test_single_prediction_from_heldout_sample() -> None:
    samples_resp = client.get("/sample-transactions")
    assert samples_resp.status_code == 200
    samples = samples_resp.json()
    assert len(samples) > 0

    first = samples[0]
    pred_resp = client.post(
        f"/predict?transaction_id={first['id']}",
        json=first["features"],
    )
    assert pred_resp.status_code == 200
    pred = pred_resp.json()
    assert pred["transaction_id"] == first["id"]
    assert pred["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert 0.0 <= pred["fraud_probability"] <= 1.0
    assert len(pred["top_contributors"]) > 0


def test_predict_rejects_class_field() -> None:
    samples = client.get("/sample-transactions").json()
    bad_payload = dict(samples[0]["features"])
    bad_payload["Class"] = 1
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_batch_prediction_csv() -> None:
    csv_path = ROOT_DIR / "artifacts" / "sample_batch.csv"
    with csv_path.open("rb") as f:
        resp = client.post(
            "/predict/batch",
            files={"file": ("sample_batch.csv", f, "text/csv")},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_processed"] == 50
    assert sum(data["summary"].values()) == 50
    assert len(data["predictions"]) == 50
