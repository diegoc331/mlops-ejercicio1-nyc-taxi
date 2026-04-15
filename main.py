"""Entry point to execute the pipeline once."""

from __future__ import annotations

import argparse

from src.config import SETTINGS
from src.pipeline import duration_prediction_flow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run NYC taxi duration pipeline once.")
    parser.add_argument("--year", type=int, default=SETTINGS.year, help="Dataset year")
    parser.add_argument(
        "--month", type=int, default=SETTINGS.month, help="Dataset month"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=SETTINGS.train_ratio,
        help="Train split ratio, e.g. 0.8 for 80/20",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    run_id = duration_prediction_flow(
        year=args.year, month=args.month, train_ratio=args.train_ratio
    )
    print(f"Pipeline completed successfully. MLflow run id: {run_id}")
