"""Serve a scheduled Prefect deployment for the academic pipeline."""

from __future__ import annotations

from src.config import SETTINGS
from src.pipeline import duration_prediction_flow


if __name__ == "__main__":
    duration_prediction_flow.serve(
        name="nyc-taxi-academic-scheduled",
        cron=SETTINGS.scheduled_cron,
        tags=["academic", "mlops", "prefect"],
        description="Scheduled training pipeline for the NYC taxi exercise.",
        parameters={
            "year": SETTINGS.year,
            "month": SETTINGS.month,
            "train_ratio": SETTINGS.train_ratio,
        },
    )
