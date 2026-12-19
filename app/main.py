"""FastAPI backend serving ML predictions, forecasting, anomaly auditing, and dashboard UI."""

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.schemas import (
    BatchTransactionRequest,
    BatchTransactionResponse,
    CsvImportRequest,
    FeedbackRequest,
    FeedbackResponse,
    PredictionResponse,
    TransactionInput,
)
from src.anomaly import ExpenseAnomalyDetector
from src.categorizer import ExpenseCategorizer
from src.config import AppConfig
from src.forecaster import SpendForecaster
from src.pipeline import run_training_pipeline


class ModelRegistry:
    """In-memory holder for loaded ML models and metrics."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.categorizer: ExpenseCategorizer = None
        self.forecaster: SpendForecaster = None
        self.anomaly_detector: ExpenseAnomalyDetector = None
        self.metrics: Dict[str, Any] = {}

    def load_or_train(self) -> None:
        cat_path = self.cfg.artifacts_dir / "categorizer.joblib"
        fc_path = self.cfg.artifacts_dir / "forecaster.joblib"
        anom_path = self.cfg.artifacts_dir / "anomaly_detector.joblib"
        metrics_path = self.cfg.reports_dir / "metrics.json"

        if not (cat_path.exists() and fc_path.exists() and anom_path.exists()):
            self.metrics = run_training_pipeline(self.cfg)
        elif metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

        self.categorizer = ExpenseCategorizer.load(str(cat_path))
        self.forecaster = SpendForecaster.load(str(fc_path))
        self.anomaly_detector = ExpenseAnomalyDetector.load(str(anom_path))


def create_app(cfg: AppConfig = None) -> FastAPI:
    app_cfg = cfg or AppConfig.load()
    registry = ModelRegistry(app_cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry.load_or_train()
        yield

    app = FastAPI(
        title="AI/ML Smart Expense Tracker",
        description="NLP expense auto-categorization, time-series spend forecasting, and anomaly detection API.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.registry = registry

    def _ensure_loaded() -> ModelRegistry:
        if registry.categorizer is None:
            registry.load_or_train()
        return registry

    def _predict_df(df: pd.DataFrame) -> List[PredictionResponse]:
        reg = _ensure_loaded()
        cat_preds = reg.categorizer.predict(df)

        scored_df = df.copy()
        scored_df["category"] = [p["category"] for p in cat_preds]
        anom_preds = reg.anomaly_detector.score(scored_df)

        outputs: List[PredictionResponse] = []
        for idx, row in df.iterrows():
            c_pred = cat_preds[idx]
            a_pred = anom_preds[idx]
            outputs.append(
                PredictionResponse(
                    description=str(row["description"]),
                    amount=round(float(row["amount"]), 2),
                    timestamp=str(row["timestamp"]),
                    predicted_category=c_pred["category"],
                    confidence=c_pred["confidence"],
                    top_candidates=c_pred["top_candidates"],
                    is_anomaly=a_pred["is_anomaly"],
                    anomaly_score=a_pred["anomaly_score"],
                    mad_z_score=a_pred["mad_z_score"],
                    ratio_to_category_median=a_pred["ratio_to_category_median"],
                    anomaly_reasons=a_pred["reasons"],
                )
            )
        return outputs

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        static_file = Path(__file__).resolve().parent / "static" / "index.html"
        return FileResponse(static_file)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        reg = _ensure_loaded()
        return {
            "status": "ok",
            "categorizer_model": reg.categorizer.best_model_name,
            "forecaster_model": reg.forecaster.best_model_name,
            "categories": reg.categorizer.classes_,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict_single(tx: TransactionInput) -> PredictionResponse:
        df = pd.DataFrame([tx.model_dump()])
        return _predict_df(df)[0]

    @app.post("/predict/batch", response_model=BatchTransactionResponse)
    def predict_batch(req: BatchTransactionRequest) -> BatchTransactionResponse:
        df = pd.DataFrame([t.model_dump() for t in req.transactions])
        results = _predict_df(df)
        return BatchTransactionResponse(
            count=len(results),
            anomaly_count=sum(1 for r in results if r.is_anomaly),
            results=results,
        )

    @app.post("/predict/csv-text", response_model=BatchTransactionResponse)
    def predict_csv_text(req: CsvImportRequest) -> BatchTransactionResponse:
        try:
            df = pd.read_csv(io.StringIO(req.csv_text))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

        required_cols = {"description", "amount"}
        if not required_cols.issubset(set(df.columns)):
            raise HTTPException(
                status_code=400,
                detail="CSV must include 'description' and 'amount' columns (optional: 'timestamp').",
            )
        if "timestamp" not in df.columns:
            df["timestamp"] = "2026-12-17 10:30:00"
        df = df[["description", "amount", "timestamp"]].dropna(subset=["description", "amount"]).reset_index(drop=True)
        if df.empty:
            raise HTTPException(status_code=400, detail="No valid transaction rows found in CSV.")

        results = _predict_df(df)
        return BatchTransactionResponse(
            count=len(results),
            anomaly_count=sum(1 for r in results if r.is_anomaly),
            results=results,
        )

    @app.post("/feedback", response_model=FeedbackResponse)
    def submit_feedback(req: FeedbackRequest) -> FeedbackResponse:
        reg = _ensure_loaded()
        if req.correct_category not in reg.cfg.categories:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown category '{req.correct_category}'. Allowed: {reg.cfg.categories}",
            )

        fb_path = reg.cfg.feedback_file
        fb_path.parent.mkdir(parents=True, exist_ok=True)
        new_row = pd.DataFrame(
            [
                {
                    "transaction_id": "FB-USER",
                    "timestamp": req.timestamp,
                    "description": req.description,
                    "amount": float(req.amount),
                    "payment_method": "User Correction",
                    "category": req.correct_category,
                    "is_anomaly_ground_truth": False,
                }
            ]
        )
        if fb_path.exists():
            existing = pd.read_csv(fb_path)
            combined = pd.concat([existing, new_row], ignore_index=True)
        else:
            combined = new_row
        combined.to_csv(fb_path, index=False)

        updated_f1 = None
        if req.retrain:
            reg.metrics = run_training_pipeline(reg.cfg, force_regenerate=False)
            reg.load_or_train()
            updated_f1 = reg.metrics["categorizer"]["test_macro_f1"]

        return FeedbackResponse(
            status="recorded",
            feedback_count=int(len(combined)),
            retrained=req.retrain,
            updated_macro_f1=updated_f1,
        )

    @app.post("/retrain")
    def retrain_models() -> Dict[str, Any]:
        reg = _ensure_loaded()
        reg.metrics = run_training_pipeline(reg.cfg, force_regenerate=False)
        reg.load_or_train()
        return {"status": "retrained", "metrics": reg.metrics}

    @app.get("/forecast")
    def get_forecast() -> Dict[str, Any]:
        reg = _ensure_loaded()
        forecast = reg.forecaster.forecast_next_month()
        forecast["model"] = reg.forecaster.best_model_name
        forecast["evaluation"] = reg.forecaster.evaluation_report
        return forecast

    @app.get("/anomalies")
    def get_anomalies(limit: int = 15) -> Dict[str, Any]:
        reg = _ensure_loaded()
        if not reg.cfg.data_file.exists():
            return {"count": 0, "anomalies": []}
        df = pd.read_csv(reg.cfg.data_file)
        scored = reg.anomaly_detector.score(df)
        flagged = []
        for idx, res in enumerate(scored):
            if res["is_anomaly"]:
                row = df.iloc[idx]
                flagged.append(
                    {
                        "transaction_id": str(row.get("transaction_id", f"ROW-{idx}")),
                        "timestamp": str(row["timestamp"]),
                        "description": str(row["description"]),
                        "amount": round(float(row["amount"]), 2),
                        "category": str(row["category"]),
                        "anomaly_score": res["anomaly_score"],
                        "mad_z_score": res["mad_z_score"],
                        "reasons": res["reasons"],
                    }
                )
        flagged.sort(key=lambda x: -x["anomaly_score"])
        return {"count": len(flagged), "anomalies": flagged[:limit]}

    @app.get("/metrics")
    def get_metrics() -> Dict[str, Any]:
        reg = _ensure_loaded()
        return reg.metrics

    return app


app = create_app()
