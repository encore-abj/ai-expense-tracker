"""Time-series monthly expense forecasting with walk-forward validation."""

from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SpendForecaster:
    """Forecasts next-month total and per-category expenses using lag + seasonal features."""

    def __init__(self, n_lags: int = 3, cv_splits: int = 4, seed: int = 42) -> None:
        self.n_lags = n_lags
        self.cv_splits = cv_splits
        self.seed = seed
        self.total_model: Pipeline = None
        self.best_model_name: str = ""
        self.residual_std: float = 0.0
        self.monthly_history: pd.DataFrame = pd.DataFrame()
        self.category_monthly: pd.DataFrame = pd.DataFrame()
        self.evaluation_report: Dict[str, Any] = {}

    def _aggregate_monthly(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        work = df.copy()
        work["ts"] = pd.to_datetime(work["timestamp"])
        work["month"] = work["ts"].dt.to_period("M").dt.to_timestamp()

        total = (
            work.groupby("month", as_index=False)["amount"]
            .sum()
            .sort_values("month")
            .reset_index(drop=True)
        )
        cat_piv = (
            work.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0.0)
            .sort_index()
        )
        return total, cat_piv

    def _build_lag_frame(self, series_df: pd.DataFrame) -> pd.DataFrame:
        df = series_df.copy()
        for lag in range(1, self.n_lags + 1):
            df[f"lag_{lag}"] = df["amount"].shift(lag)
        df["rolling_mean_3"] = df["amount"].shift(1).rolling(window=min(3, self.n_lags)).mean()
        month_num = df["month"].dt.month.astype(float)
        df["month_sin"] = np.sin(2.0 * np.pi * month_num / 12.0)
        df["month_cos"] = np.cos(2.0 * np.pi * month_num / 12.0)
        df["trend_idx"] = np.arange(len(df), dtype=float)
        return df.dropna().reset_index(drop=True)

    def _candidates(self) -> Dict[str, Pipeline]:
        return {
            "Ridge": Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=1.5))]),
            "GradientBoosting": Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "reg",
                        GradientBoostingRegressor(
                            n_estimators=80, max_depth=2, learning_rate=0.08, random_state=self.seed
                        ),
                    ),
                ]
            ),
        }

    def fit_and_evaluate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Train and evaluate total monthly spend forecaster using TimeSeriesSplit without leakage."""
        total, cat_piv = self._aggregate_monthly(df)
        self.monthly_history = total
        self.category_monthly = cat_piv

        lagged = self._build_lag_frame(total)
        feature_cols = [c for c in lagged.columns if c not in ("month", "amount")]
        X = lagged[feature_cols].to_numpy(dtype=float)
        y = lagged["amount"].to_numpy(dtype=float)

        n_splits = min(self.cv_splits, max(2, len(lagged) - 2))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        cv_summary: Dict[str, Dict[str, float]] = {}
        best_name = ""
        best_mae = float("inf")
        best_residuals: List[float] = []

        for name, pipe in self._candidates().items():
            preds_all, trues_all = [], []
            for train_idx, test_idx in tscv.split(X):
                pipe.fit(X[train_idx], y[train_idx])
                preds = pipe.predict(X[test_idx])
                preds_all.extend(preds.tolist())
                trues_all.extend(y[test_idx].tolist())

            mae = float(mean_absolute_error(trues_all, preds_all))
            rmse = float(root_mean_squared_error(trues_all, preds_all))
            mape = float(mean_absolute_percentage_error(trues_all, preds_all))
            cv_summary[name] = {
                "cv_mae": round(mae, 2),
                "cv_rmse": round(rmse, 2),
                "cv_mape": round(mape, 4),
            }
            if mae < best_mae:
                best_mae = mae
                best_name = name
                best_residuals = (np.array(trues_all) - np.array(preds_all)).tolist()

        self.best_model_name = best_name
        self.residual_std = float(np.std(best_residuals)) if len(best_residuals) > 1 else best_mae
        self.total_model = self._candidates()[best_name]
        self.total_model.fit(X, y)

        self.evaluation_report = {
            "best_model": best_name,
            "months_observed": int(len(total)),
            "time_series_cv_splits": int(n_splits),
            "cv_comparison": cv_summary,
        }
        return self.evaluation_report

    def forecast_next_month(self) -> Dict[str, Any]:
        """Predict next month's total spend (with 95% interval) and per-category breakdown."""
        if self.total_model is None or self.monthly_history.empty:
            raise RuntimeError("Forecaster is not trained. Call fit_and_evaluate() or load() first.")

        last_month = pd.Timestamp(self.monthly_history["month"].iloc[-1])
        next_month = (last_month + pd.DateOffset(months=1)).to_pydatetime()

        amounts = self.monthly_history["amount"].to_numpy(dtype=float)
        lags = [float(amounts[-lag]) for lag in range(1, self.n_lags + 1)]
        rolling_mean = float(np.mean(amounts[-min(3, self.n_lags) :]))
        m_num = float(next_month.month)
        trend_idx = float(len(amounts))

        x_next = np.array(
            [lags + [rolling_mean, np.sin(2.0 * np.pi * m_num / 12.0), np.cos(2.0 * np.pi * m_num / 12.0), trend_idx]],
            dtype=float,
        )
        predicted_total = float(max(0.0, self.total_model.predict(x_next)[0]))
        margin = 1.96 * self.residual_std

        # Category breakdown using recency-weighted moving average scaled to predicted total
        weights = np.array([0.5, 0.3, 0.2])
        recent = self.category_monthly.tail(3)
        w = weights[: len(recent)][::-1]
        w = w / w.sum()
        raw_cat_pred = (recent.to_numpy(dtype=float) * w[:, None]).sum(axis=0)
        raw_sum = float(raw_cat_pred.sum()) or 1.0
        scaled_cat_pred = raw_cat_pred * (predicted_total / raw_sum)

        by_category = {
            str(cat): round(float(val), 2)
            for cat, val in sorted(zip(self.category_monthly.columns, scaled_cat_pred), key=lambda kv: -kv[1])
        }

        history_records = [
            {"month": pd.Timestamp(r["month"]).strftime("%Y-%m"), "total_spend": round(float(r["amount"]), 2)}
            for _, r in self.monthly_history.tail(12).iterrows()
        ]

        return {
            "forecast_month": next_month.strftime("%Y-%m"),
            "predicted_total": round(predicted_total, 2),
            "confidence_interval_95": {
                "low": round(max(0.0, predicted_total - margin), 2),
                "high": round(predicted_total + margin, 2),
            },
            "by_category": by_category,
            "recent_history": history_records,
        }

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "total_model": self.total_model,
                "best_model_name": self.best_model_name,
                "residual_std": self.residual_std,
                "monthly_history": self.monthly_history,
                "category_monthly": self.category_monthly,
                "n_lags": self.n_lags,
                "evaluation_report": self.evaluation_report,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "SpendForecaster":
        payload = joblib.load(path)
        obj = cls(n_lags=payload["n_lags"])
        obj.total_model = payload["total_model"]
        obj.best_model_name = payload["best_model_name"]
        obj.residual_std = payload["residual_std"]
        obj.monthly_history = payload["monthly_history"]
        obj.category_monthly = payload["category_monthly"]
        obj.evaluation_report = payload["evaluation_report"]
        return obj
