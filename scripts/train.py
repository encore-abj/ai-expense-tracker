"""CLI entry point to generate data (if needed), train all ML models, and print evaluation metrics."""

import argparse
import json

from src.config import AppConfig
from src.pipeline import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI/ML Expense Tracker models")
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate synthetic transaction dataset before training",
    )
    args = parser.parse_args()

    cfg = AppConfig.load()
    metrics = run_training_pipeline(cfg, force_regenerate=args.regenerate)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
