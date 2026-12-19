"""End-to-end training, evaluation, and artifact persistence pipeline."""

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.anomaly import ExpenseAnomalyDetector
from src.categorizer import ExpenseCategorizer
from src.config import AppConfig
from src.data_generator import generate_transactions, save_transactions
from src.forecaster import SpendForecaster


def run_training_pipeline(cfg: AppConfig, force_regenerate: bool = False) -> Dict[str, Any]:
    """Generate/load dataset, incorporate user feedback if present, train all 3 ML models, and save artifacts."""
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    if force_regenerate or not cfg.data_file.exists():
        df = generate_transactions(
            n_months=cfg.n_months,
            avg_monthly_transactions=cfg.avg_monthly_transactions,
            anomaly_rate=cfg.anomaly_rate,
            seed=cfg.seed,
        )
        save_transactions(df, cfg.data_file)
    else:
        df = pd.read_csv(cfg.data_file)

    # Incorporate active-learning user feedback corrections if present
    train_df = df.copy()
    if cfg.feedback_file.exists():
        fb = pd.read_csv(cfg.feedback_file)
        if not fb.empty:
            train_df = pd.concat([train_df, fb], ignore_index=True)

    categorizer = ExpenseCategorizer(
        tfidf_max_features=cfg.tfidf_max_features,
        word_ngram_range=cfg.word_ngram_range,
        char_ngram_range=cfg.char_ngram_range,
        cv_folds=cfg.cv_folds,
        test_size=cfg.test_size,
        seed=cfg.seed,
    )
    cat_metrics = categorizer.fit_and_evaluate(train_df)
    categorizer.save(str(cfg.artifacts_dir / "categorizer.joblib"))

    forecaster = SpendForecaster(
        n_lags=cfg.n_lags,
        cv_splits=cfg.forecast_cv_splits,
        seed=cfg.seed,
    )
    fc_metrics = forecaster.fit_and_evaluate(df)
    forecaster.save(str(cfg.artifacts_dir / "forecaster.joblib"))

    anomaly_detector = ExpenseAnomalyDetector(
        contamination=cfg.contamination,
        mad_z_threshold=cfg.mad_z_threshold,
        seed=cfg.seed,
    )
    anom_metrics = anomaly_detector.fit(df)
    anomaly_detector.save(str(cfg.artifacts_dir / "anomaly_detector.joblib"))

    metrics_bundle = {
        "dataset": {
            "total_transactions": int(len(df)),
            "feedback_samples": int(len(train_df) - len(df)),
            "categories": sorted(df["category"].unique().tolist()),
            "date_range": {
                "start": str(df["timestamp"].min()),
                "end": str(df["timestamp"].max()),
            },
        },
        "categorizer": cat_metrics,
        "forecaster": fc_metrics,
        "anomaly_detector": anom_metrics,
    }

    report_path = cfg.reports_dir / "metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics_bundle, f, indent=2)

    return metrics_bundle
