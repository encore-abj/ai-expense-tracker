"""Tests for synthetic data generation and NLP/temporal feature engineering."""

from src.data_generator import generate_transactions
from src.features import build_transaction_preprocessor, normalize_description


def test_normalize_description_strips_noise():
    assert normalize_description("POS DEBIT STARBUCKS #4821") == "starbucks"
    assert normalize_description("SQ *WHOLE FOODS MARKET*9K2A1") == "whole foods market"
    assert normalize_description("TST* CHIPOTLE MEXICAN GRILL - NYC") == "chipotle mexican grill nyc"


def test_generate_transactions_reproducible_and_valid():
    df1 = generate_transactions(n_months=6, avg_monthly_transactions=50, seed=42)
    df2 = generate_transactions(n_months=6, avg_monthly_transactions=50, seed=42)
    assert df1.equals(df2)
    assert len(df1) > 200
    assert {"transaction_id", "timestamp", "description", "amount", "category"}.issubset(df1.columns)
    assert (df1["amount"] > 0).all()


def test_feature_pipeline_transforms_shape():
    df = generate_transactions(n_months=4, avg_monthly_transactions=30, seed=7)
    pre = build_transaction_preprocessor(tfidf_max_features=100)
    X = pre.fit_transform(df[["description", "amount", "timestamp"]])
    assert X.shape[0] == len(df)
    assert X.shape[1] > 10
