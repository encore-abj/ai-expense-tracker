"""Supervised NLP + tabular expense categorization with model comparison and evaluation."""

from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.features import build_transaction_preprocessor


class ExpenseCategorizer:
    """Multi-model expense categorizer supporting CV benchmarking, confidence scoring, and persistence."""

    def __init__(
        self,
        tfidf_max_features: int = 2500,
        word_ngram_range: tuple = (1, 2),
        char_ngram_range: tuple = (3, 5),
        cv_folds: int = 5,
        test_size: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.tfidf_max_features = tfidf_max_features
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range
        self.cv_folds = cv_folds
        self.test_size = test_size
        self.seed = seed
        self.pipeline: Pipeline = None
        self.best_model_name: str = ""
        self.classes_: List[str] = []
        self.evaluation_report: Dict[str, Any] = {}

    def _build_candidates(self) -> Dict[str, Any]:
        return {
            "LogisticRegression": LogisticRegression(
                max_iter=1500, C=2.0, class_weight="balanced", random_state=self.seed
            ),
            "CalibratedLinearSVC": CalibratedClassifierCV(
                estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=self.seed),
                cv=3,
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=150, max_depth=24, class_weight="balanced", random_state=self.seed, n_jobs=1
            ),
        }

    def _make_pipeline(self, estimator: Any) -> Pipeline:
        preprocessor = build_transaction_preprocessor(
            tfidf_max_features=self.tfidf_max_features,
            word_ngram_range=self.word_ngram_range,
            char_ngram_range=self.char_ngram_range,
        )
        return Pipeline([("features", preprocessor), ("clf", estimator)])

    def fit_and_evaluate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run stratified CV model comparison, evaluate best model on hold-out test, then refit on all data."""
        feature_cols = ["description", "amount", "timestamp"]
        X = df[feature_cols].copy()
        y = df["category"].astype(str)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.seed
        )

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        cv_results: Dict[str, Dict[str, float]] = {}
        best_name = ""
        best_cv_f1 = -1.0

        candidates = self._build_candidates()
        for name, est in candidates.items():
            pipe = self._make_pipeline(est)
            scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
                n_jobs=1,
            )
            mean_f1 = float(np.mean(scores["test_macro_f1"]))
            std_f1 = float(np.std(scores["test_macro_f1"]))
            mean_acc = float(np.mean(scores["test_accuracy"]))
            cv_results[name] = {
                "cv_macro_f1_mean": round(mean_f1, 4),
                "cv_macro_f1_std": round(std_f1, 4),
                "cv_accuracy_mean": round(mean_acc, 4),
            }
            if mean_f1 > best_cv_f1:
                best_cv_f1 = mean_f1
                best_name = name

        # Evaluate winning model on held-out test set
        eval_pipe = self._make_pipeline(self._build_candidates()[best_name])
        eval_pipe.fit(X_train, y_train)
        y_pred = eval_pipe.predict(X_test)

        labels = sorted(y.unique().tolist())
        per_class = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

        self.evaluation_report = {
            "best_model": best_name,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "cv_comparison": cv_results,
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "test_weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
            "labels": labels,
            "confusion_matrix": cm,
            "per_class_metrics": {
                lbl: {
                    "precision": round(float(per_class[lbl]["precision"]), 4),
                    "recall": round(float(per_class[lbl]["recall"]), 4),
                    "f1": round(float(per_class[lbl]["f1-score"]), 4),
                    "support": int(per_class[lbl]["support"]),
                }
                for lbl in labels
            },
        }

        # Refit winning pipeline on full dataset for production inference
        self.best_model_name = best_name
        self.pipeline = self._make_pipeline(self._build_candidates()[best_name])
        self.pipeline.fit(X, y)
        self.classes_ = list(self.pipeline.classes_)
        return self.evaluation_report

    def predict(
        self,
        transactions: pd.DataFrame,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Predict categories and calibrated confidence scores for a DataFrame of transactions."""
        if self.pipeline is None:
            raise RuntimeError("Categorizer is not trained. Call fit_and_evaluate() or load() first.")

        req = transactions[["description", "amount", "timestamp"]].copy()
        probs = self.pipeline.predict_proba(req)
        results: List[Dict[str, Any]] = []

        for row_probs in probs:
            ranked_idx = np.argsort(row_probs)[::-1]
            top_idx = ranked_idx[0]
            top_candidates = [
                {
                    "category": str(self.classes_[i]),
                    "confidence": round(float(row_probs[i]), 4),
                }
                for i in ranked_idx[:top_k]
            ]
            results.append(
                {
                    "category": str(self.classes_[top_idx]),
                    "confidence": round(float(row_probs[top_idx]), 4),
                    "top_candidates": top_candidates,
                }
            )
        return results

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "best_model_name": self.best_model_name,
                "classes_": self.classes_,
                "evaluation_report": self.evaluation_report,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "ExpenseCategorizer":
        payload = joblib.load(path)
        obj = cls()
        obj.pipeline = payload["pipeline"]
        obj.best_model_name = payload["best_model_name"]
        obj.classes_ = payload["classes_"]
        obj.evaluation_report = payload["evaluation_report"]
        return obj
