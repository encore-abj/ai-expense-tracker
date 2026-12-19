"""Integration tests for FastAPI endpoints."""

from fastapi.testclient import TestClient

from app.main import create_app
from src.config import AppConfig


def _isolated_config(tmp_path) -> AppConfig:
    base = AppConfig.load()
    return AppConfig(
        root=tmp_path,
        seed=42,
        data_file=tmp_path / "data" / "transactions.csv",
        feedback_file=tmp_path / "data" / "feedback.csv",
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        n_months=10,
        avg_monthly_transactions=50,
        anomaly_rate=0.04,
        categories=base.categories,
        test_size=0.2,
        cv_folds=3,
        tfidf_max_features=300,
        char_ngram_range=base.char_ngram_range,
        word_ngram_range=base.word_ngram_range,
        n_lags=3,
        forecast_cv_splits=3,
        contamination=0.04,
        mad_z_threshold=3.5,
    )


def test_api_end_to_end(tmp_path):
    app = create_app(_isolated_config(tmp_path))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        pred = client.post(
            "/predict",
            json={
                "description": "POS DEBIT STARBUCKS #1204",
                "amount": 7.25,
                "timestamp": "2026-12-17 09:00:00",
            },
        )
        assert pred.status_code == 200
        body = pred.json()
        assert body["predicted_category"] == "Food & Dining"
        assert body["is_anomaly"] is False

        anom_pred = client.post(
            "/predict",
            json={
                "description": "TST* CHIPOTLE MEXICAN GRILL",
                "amount": 490.00,
                "timestamp": "2026-12-17 22:00:00",
            },
        )
        assert anom_pred.status_code == 200
        assert anom_pred.json()["is_anomaly"] is True

        csv_res = client.post(
            "/predict/csv-text",
            json={
                "csv_text": "description,amount,timestamp\nWHOLE FOODS MARKET #10,82.10,2026-12-16 17:30:00\nNETFLIX.COM,17.99,2026-12-15 12:00:00"
            },
        )
        assert csv_res.status_code == 200
        assert csv_res.json()["count"] == 2

        fc = client.get("/forecast")
        assert fc.status_code == 200
        assert fc.json()["predicted_total"] > 0

        anoms = client.get("/anomalies?limit=5")
        assert anoms.status_code == 200
        assert anoms.json()["count"] > 0

        fb = client.post(
            "/feedback",
            json={
                "description": "AMZN DIGITAL VIDEO",
                "amount": 14.99,
                "correct_category": "Entertainment",
                "retrain": False,
            },
        )
        assert fb.status_code == 200
        assert fb.json()["feedback_count"] == 1
