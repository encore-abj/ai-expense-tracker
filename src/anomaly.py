"""Unsupervised expense anomaly detection combining Isolation Forest and per-category MAD Z-score."""

from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler


class ExpenseAnomalyDetector:
    """Detects unusual overspend or atypical transactions with human-readable explanations."""

    def __init__(
        self,
        contamination: float = 0.04,
        mad_z_threshold: float = 3.5,
        seed: int = 42,
    ) -> None:
        self.contamination = contamination
        self.mad_z_threshold = mad_z_threshold
        self.seed = seed
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=150, contamination=contamination, random_state=seed
        )
        self.category_stats: Dict[str, Dict[str, float]] = {}
        self.global_median: float = 50.0
        self.global_mad: float = 20.0
        self.evaluation_report: Dict[str, Any] = {}

    def _compute_category_stats(self, df: pd.DataFrame) -> None:
        amounts = df["amount"].astype(float)
        self.global_median = float(np.median(amounts))
        self.global_mad = float(np.median(np.abs(amounts - self.global_median))) or 1.0

        self.category_stats = {}
        for cat, grp in df.groupby("category"):
            vals = grp["amount"].to_numpy(dtype=float)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) or max(1.0, med * 0.25)
            p95 = float(np.percentile(vals, 95))
            self.category_stats[str(cat)] = {"median": med, "mad": mad, "p95": p95}

    def _extract_matrix(self, df: pd.DataFrame) -> tuple:
        amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        cats = df["category"].astype(str).tolist()
        ts = pd.to_datetime(df["timestamp"], errors="coerce").fillna(pd.Timestamp("2026-01-01"))
        hours = ts.dt.hour.to_numpy(dtype=float)
        is_weekend = (ts.dt.dayofweek >= 5).to_numpy(dtype=float)

        medians = np.array(
            [self.category_stats.get(c, {}).get("median", self.global_median) for c in cats],
            dtype=float,
        )
        mads = np.array(
            [self.category_stats.get(c, {}).get("mad", self.global_mad) for c in cats],
            dtype=float,
        )
        ratio_to_med = amounts / np.maximum(medians, 1.0)
        mad_z = 0.6745 * (amounts - medians) / np.maximum(mads, 1.0)

        matrix = np.column_stack(
            [np.log1p(np.maximum(amounts, 0.0)), np.log1p(np.maximum(ratio_to_med, 0.0)), mad_z, hours, is_weekend]
        )
        return matrix, ratio_to_med, mad_z, medians

    def fit(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Fit unsupervised IsolationForest and robust per-category statistics (never reads ground truth labels)."""
        self._compute_category_stats(df)
        matrix, _, _, _ = self._extract_matrix(df)
        scaled = self.scaler.fit_transform(matrix)
        self.iso_forest.fit(scaled)

        # Offline evaluation if ground-truth labels exist in dataset
        if "is_anomaly_ground_truth" in df.columns:
            preds = self.score(df)
            y_true = df["is_anomaly_ground_truth"].astype(bool).to_numpy()
            y_pred = np.array([p["is_anomaly"] for p in preds], dtype=bool)
            self.evaluation_report = {
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "flagged_count": int(y_pred.sum()),
                "total_samples": int(len(y_true)),
            }
        else:
            self.evaluation_report = {"total_samples": int(len(df))}

        return self.evaluation_report

    def score(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Score transactions and explain any flagged anomalies."""
        matrix, ratio_to_med, mad_z, medians = self._extract_matrix(df)
        scaled = self.scaler.transform(matrix)
        iso_flags = self.iso_forest.predict(scaled) == -1
        iso_scores = -self.iso_forest.decision_function(scaled)  # higher = more anomalous

        results: List[Dict[str, Any]] = []
        amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        cats = df["category"].astype(str).tolist()

        for i in range(len(df)):
            high_mad = bool(mad_z[i] >= self.mad_z_threshold)
            iso_anom = bool(iso_flags[i] and ratio_to_med[i] >= 1.8)
            is_anomaly = high_mad or iso_anom

            reasons: List[str] = []
            if high_mad:
                reasons.append(
                    f"Amount ${amounts[i]:.2f} is {ratio_to_med[i]:.1f}x the {cats[i]} median (${medians[i]:.2f}, MAD Z={mad_z[i]:.1f})"
                )
            elif iso_anom:
                reasons.append(
                    f"Unusual spend pattern for {cats[i]} (${amounts[i]:.2f} vs ${medians[i]:.2f} median)"
                )

            results.append(
                {
                    "is_anomaly": is_anomaly,
                    "anomaly_score": round(float(iso_scores[i]), 4),
                    "mad_z_score": round(float(mad_z[i]), 2),
                    "ratio_to_category_median": round(float(ratio_to_med[i]), 2),
                    "reasons": reasons,
                }
            )
        return results

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "contamination": self.contamination,
                "mad_z_threshold": self.mad_z_threshold,
                "seed": self.seed,
                "scaler": self.scaler,
                "iso_forest": self.iso_forest,
                "category_stats": self.category_stats,
                "global_median": self.global_median,
                "global_mad": self.global_mad,
                "evaluation_report": self.evaluation_report,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "ExpenseAnomalyDetector":
        payload = joblib.load(path)
        obj = cls(
            contamination=payload["contamination"],
            mad_z_threshold=payload["mad_z_threshold"],
            seed=payload["seed"],
        )
        obj.scaler = payload["scaler"]
        obj.iso_forest = payload["iso_forest"]
        obj.category_stats = payload["category_stats"]
        obj.global_median = payload["global_median"]
        obj.global_mad = payload["global_mad"]
        obj.evaluation_report = payload["evaluation_report"]
        return obj
