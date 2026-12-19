"""Pydantic schemas for FastAPI endpoints."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    description: str = Field(..., min_length=1, examples=["POS DEBIT STARBUCKS #0421"])
    amount: float = Field(..., gt=0, examples=[14.75])
    timestamp: str = Field(
        default="2026-12-17 10:30:00",
        examples=["2026-12-17 10:30:00"],
    )


class CategoryCandidate(BaseModel):
    category: str
    confidence: float


class PredictionResponse(BaseModel):
    description: str
    amount: float
    timestamp: str
    predicted_category: str
    confidence: float
    top_candidates: List[CategoryCandidate]
    is_anomaly: bool
    anomaly_score: float
    mad_z_score: float
    ratio_to_category_median: float
    anomaly_reasons: List[str]


class BatchTransactionRequest(BaseModel):
    transactions: List[TransactionInput] = Field(..., min_length=1)


class BatchTransactionResponse(BaseModel):
    count: int
    anomaly_count: int
    results: List[PredictionResponse]


class CsvImportRequest(BaseModel):
    csv_text: str = Field(..., min_length=5)


class FeedbackRequest(BaseModel):
    description: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0)
    timestamp: str = Field(default="2026-12-17 10:30:00")
    correct_category: str = Field(..., min_length=1)
    retrain: bool = False


class FeedbackResponse(BaseModel):
    status: str
    feedback_count: int
    retrained: bool
    updated_macro_f1: Optional[float] = None
