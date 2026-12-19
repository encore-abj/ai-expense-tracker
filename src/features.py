"""Shared text normalization and feature engineering transformers."""

import re
from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_BANK_PREFIX_RE = re.compile(r"^(pos debit|sq \*|tst\*|online|visa|ach)\s*")
_STORE_ID_RE = re.compile(r"(#\d+|\*[a-z0-9]+|\b\d{3,}\b)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_description(text: str) -> str:
    """Clean noisy bank-statement merchant descriptions for NLP vectorization."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = _BANK_PREFIX_RE.sub("", cleaned)
    cleaned = _STORE_ID_RE.sub(" ", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class TextCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying normalize_description to a 1D text column."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            series = X
        else:
            series = pd.Series(list(X))
        return [normalize_description(val) for val in series.fillna("").astype(str)]


class NumericTemporalExtractor(BaseEstimator, TransformerMixin):
    """Extract log-amount and cyclical/weekend temporal features from transaction DataFrames."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
        log_amount = np.log1p(amounts.to_numpy(dtype=float))

        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], errors="coerce").fillna(pd.Timestamp("2026-01-01"))
        else:
            ts = pd.Series([pd.Timestamp("2026-01-01")] * len(df))

        dow = ts.dt.dayofweek.to_numpy(dtype=float)
        is_weekend = (dow >= 5).astype(float)
        month = ts.dt.month.to_numpy(dtype=float)
        month_sin = np.sin(2.0 * np.pi * month / 12.0)
        month_cos = np.cos(2.0 * np.pi * month / 12.0)

        return np.column_stack([log_amount, dow, is_weekend, month_sin, month_cos])


def build_transaction_preprocessor(
    tfidf_max_features: int = 2500,
    word_ngram_range: tuple = (1, 2),
    char_ngram_range: tuple = (3, 5),
) -> ColumnTransformer:
    """Build unified ColumnTransformer combining NLP TF-IDF features and numeric/temporal features."""
    word_pipe = Pipeline(
        [
            ("clean", TextCleaner()),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=tfidf_max_features,
                    ngram_range=word_ngram_range,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    char_pipe = Pipeline(
        [
            ("clean", TextCleaner()),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    max_features=tfidf_max_features,
                    ngram_range=char_ngram_range,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    num_pipe = Pipeline(
        [
            ("extract", NumericTemporalExtractor()),
            ("scale", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("word_tfidf", word_pipe, "description"),
            ("char_tfidf", char_pipe, "description"),
            ("num_temporal", num_pipe, ["amount", "timestamp"]),
        ],
        sparse_threshold=0.3,
    )
