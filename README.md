# AI/ML Smart Expense Tracker

An end-to-end **Machine Learning & NLP financial intelligence platform** that automates transaction categorization, forecasts monthly expenses without temporal data leakage, detects anomalous spending with human-readable explanations, and serves predictions via a **FastAPI** REST service and interactive web dashboard.

Designed and structured to align with **AI/ML Intern** job descriptions covering tabular + NLP feature engineering, cross-validated model selection, time-series forecasting, unsupervised anomaly detection, human-in-the-loop feedback, API deployment, and automated testing.

---

## Key Capabilities & ML Architecture

1. **NLP + Tabular Expense Auto-Categorizer (`src/categorizer.py`, `src/features.py`)**
   - Normalizes noisy bank-statement strings (strips POS prefixes like `POS DEBIT`, `SQ *`, `TST*`, store numbers `#4821`, card codes `*2K9P1`, and handles OCR/typo noise).
   - Combines **word n-gram TF-IDF `(1, 2)`**, **character n-gram TF-IDF `(3, 5)`**, and **engineered numeric/temporal features** (`log1p(amount)`, day of week, weekend indicator, cyclical month `sin`/`cos`) via scikit-learn `ColumnTransformer`.
   - Benchmarks **Logistic Regression**, **Calibrated LinearSVC**, and **Random Forest** with 5-fold `StratifiedKFold` cross-validation, selects the top model by Macro-F1, and serves calibrated top-k category confidence scores.

2. **Time-Series Monthly Spend Forecaster (`src/forecaster.py`)**
   - Aggregates monthly total and category-level spend, engineering lag features (`lag_1..lag_3`), rolling 3-month mean, trend index, and cyclical seasonality features strictly from past observations.
   - Evaluates **Ridge Regression** vs. **Gradient Boosting Regressor** using 4-split `TimeSeriesSplit` walk-forward validation (MAE, RMSE, MAPE) and outputs next-month forecasts with 95% residual prediction intervals.

3. **Unsupervised Spend Anomaly Detection (`src/anomaly.py`)**
   - Combines **Isolation Forest** with per-category **robust MAD Z-scores** (`0.6745 * (amount - median) / MAD`) to flag unusual overspend without requiring anomaly labels during training.
   - Generates human-readable explanations (e.g., ratio to category median and MAD Z-score).

4. **FastAPI Service, Human-in-the-Loop Feedback & Dashboard (`app/main.py`, `app/static/index.html`)**
   - Endpoints: `GET /health`, `POST /predict`, `POST /predict/batch`, `POST /predict/csv-text`, `POST /feedback`, `POST /retrain`, `GET /forecast`, `GET /anomalies`, `GET /metrics`.
   - Built-in single-page web UI at `/` for live transaction classification, batch CSV auditing, forecast visualization, and model benchmarking.

---

## Verified Benchmark Results

Evaluated on 2,585 synthetic transactions across 8 expense categories (`2025-06-01` to `2026-11-30`, `seed=42`):

| Component | Model / Method | Validation / Evaluation Metric | Result |
| :--- | :--- | :--- | :--- |
| **Categorizer** | `LogisticRegression` *(best of 3)* | 5-Fold CV Macro-F1 / Held-out Test Macro-F1 | **1.0000** CV / **0.9987** Test (99.81% Acc) |
| **Categorizer** | `CalibratedLinearSVC` | 5-Fold CV Macro-F1 | 1.0000 |
| **Categorizer** | `RandomForest` | 5-Fold CV Macro-F1 | 0.9966 |
| **Forecaster** | `GradientBoosting` *(best of 2)* | 4-Split `TimeSeriesSplit` CV | **MAE \$1,792.11** \| RMSE \$2,138.87 \| **MAPE 15.58%** |
| **Forecaster** | `Ridge` | 4-Split `TimeSeriesSplit` CV | MAE \$3,617.43 \| RMSE \$4,447.66 \| MAPE 32.72% |
| **Anomaly Detector** | `IsolationForest` + MAD Z-score | Unsupervised Offline Eval (144 flagged) | **Recall 95.83%** \| Precision 63.89% \| **F1 76.67%** |

---

## Project Structure

```text
ai-expense-tracker/
├── app/
│   ├── main.py              # FastAPI REST API + dashboard server
│   ├── schemas.py           # Pydantic request/response contracts
│   └── static/index.html    # Interactive web UI
├── scripts/
│   └── train.py             # CLI training & evaluation entrypoint
├── src/
│   ├── config.py            # YAML configuration loader
│   ├── data_generator.py    # Synthetic noisy transaction generator
│   ├── features.py          # Text normalization & ColumnTransformer pipeline
│   ├── categorizer.py       # Multi-model NLP/tabular classifier
│   ├── forecaster.py        # Walk-forward time-series spend forecaster
│   ├── anomaly.py           # Unsupervised Isolation Forest + MAD detector
│   └── pipeline.py          # End-to-end training & metrics orchestration
├── tests/
│   ├── test_data_and_features.py
│   ├── test_models.py
│   └── test_api.py
├── config.yaml
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows (or source .venv/bin/activate on Linux/macOS)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate data, train all models, and save metrics report
python -m scripts.train --regenerate

# 4. Run unit & API integration tests
pytest -v

# 5. Start the FastAPI server & interactive dashboard
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/docs` for Swagger API docs).

---

## Resume-Ready Bullet Points (AI/ML Intern JD Aligned)

- **AI/ML Smart Expense Tracker** | *Python, Scikit-learn, Pandas, FastAPI, Pydantic, Pytest*
  - Built an end-to-end ML pipeline for financial transaction categorization combining word/character TF-IDF n-grams with engineered temporal/amount features in a `ColumnTransformer`, benchmarking Logistic Regression, Calibrated LinearSVC, and Random Forest via 5-fold stratified CV (**0.9987** held-out Macro-F1 across 8 categories).
  - Developed a leakage-free monthly spend forecaster using lag, rolling-window, and cyclical seasonality features validated with `TimeSeriesSplit` (`GradientBoostingRegressor` reducing CV MAE by **50.5%** vs. Ridge baseline to **15.58% MAPE**).
  - Implemented unsupervised spend anomaly detection combining `IsolationForest` with per-category robust MAD Z-scores (**95.83% recall**, **0.7667 F1**) and explainable outlier alerts.
  - Deployed inference, batch CSV scoring, forecasting, and active-learning feedback endpoints via **FastAPI** with an interactive dashboard and automated `pytest` integration coverage.
