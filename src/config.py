"""Configuration loader for the AI/ML Expense Tracker."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Resolved application configuration."""

    root: Path
    seed: int
    data_file: Path
    feedback_file: Path
    artifacts_dir: Path
    reports_dir: Path
    n_months: int
    avg_monthly_transactions: int
    anomaly_rate: float
    categories: List[str]
    test_size: float
    cv_folds: int
    tfidf_max_features: int
    char_ngram_range: tuple
    word_ngram_range: tuple
    n_lags: int
    forecast_cv_splits: int
    contamination: float
    mad_z_threshold: float

    @classmethod
    def load(cls, config_path: Path = PROJECT_ROOT / "config.yaml") -> "AppConfig":
        """Load configuration from YAML and resolve paths relative to project root."""
        with open(config_path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f)

        paths = raw["paths"]
        data_cfg = raw["data"]
        cat_cfg = raw["categorizer"]
        fc_cfg = raw["forecaster"]
        anom_cfg = raw["anomaly"]

        return cls(
            root=PROJECT_ROOT,
            seed=int(raw["project"]["seed"]),
            data_file=PROJECT_ROOT / paths["data_file"],
            feedback_file=PROJECT_ROOT / paths["feedback_file"],
            artifacts_dir=PROJECT_ROOT / paths["artifacts_dir"],
            reports_dir=PROJECT_ROOT / paths["reports_dir"],
            n_months=int(data_cfg["n_months"]),
            avg_monthly_transactions=int(data_cfg["avg_monthly_transactions"]),
            anomaly_rate=float(data_cfg["anomaly_rate"]),
            categories=list(raw["categories"]),
            test_size=float(cat_cfg["test_size"]),
            cv_folds=int(cat_cfg["cv_folds"]),
            tfidf_max_features=int(cat_cfg["tfidf_max_features"]),
            char_ngram_range=tuple(cat_cfg["char_ngram_range"]),
            word_ngram_range=tuple(cat_cfg["word_ngram_range"]),
            n_lags=int(fc_cfg["n_lags"]),
            forecast_cv_splits=int(fc_cfg["cv_splits"]),
            contamination=float(anom_cfg["contamination"]),
            mad_z_threshold=float(anom_cfg["mad_z_threshold"]),
        )
