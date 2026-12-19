"""Tests for supervised categorizer, time-series forecaster, and anomaly detector."""

from src.anomaly import ExpenseAnomalyDetector
from src.categorizer import ExpenseCategorizer
from src.data_generator import generate_transactions
from src.forecaster import SpendForecaster


def test_categorizer_trains_evaluates_and_predicts(tmp_path):
    df = generate_transactions(n_months=6, avg_monthly_transactions=60, seed=42)
    cat = ExpenseCategorizer(tfidf_max_features=300, cv_folds=3, seed=42)
    report = cat.fit_and_evaluate(df)

    assert report["test_macro_f1"] > 0.85
    assert report["best_model"] in report["cv_comparison"]

    preds = cat.predict(df.head(3), top_k=2)
    assert len(preds) == 3
    assert len(preds[0]["top_candidates"]) == 2
    assert 0.0 <= preds[0]["confidence"] <= 1.0

    save_path = tmp_path / "cat.joblib"
    cat.save(str(save_path))
    loaded = ExpenseCategorizer.load(str(save_path))
    assert loaded.predict(df.head(1))[0]["category"] == preds[0]["category"]


def test_forecaster_walk_forward_and_prediction():
    df = generate_transactions(n_months=12, avg_monthly_transactions=80, seed=42)
    fc = SpendForecaster(n_lags=3, cv_splits=3, seed=42)
    report = fc.fit_and_evaluate(df)

    assert report["months_observed"] == 12
    assert report["best_model"] in ("Ridge", "GradientBoosting")

    pred = fc.forecast_next_month()
    assert pred["predicted_total"] > 0
    assert pred["confidence_interval_95"]["low"] <= pred["predicted_total"]
    assert pred["confidence_interval_95"]["high"] >= pred["predicted_total"]
    assert len(pred["by_category"]) >= 4


def test_anomaly_detector_flags_extreme_overspend():
    df = generate_transactions(n_months=6, avg_monthly_transactions=60, anomaly_rate=0.05, seed=42)
    det = ExpenseAnomalyDetector(contamination=0.05, mad_z_threshold=3.5, seed=42)
    report = det.fit(df)

    assert report["flagged_count"] > 0
    assert report["precision"] > 0.5

    extreme = df.head(1).copy()
    extreme["category"] = "Food & Dining"
    extreme["amount"] = 950.00
    scored = det.score(extreme)[0]
    assert scored["is_anomaly"] is True
    assert len(scored["reasons"]) >= 1
