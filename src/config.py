"""Project-wide configuration values.

This file centralizes defaults so the pipeline is easier to maintain and explain.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for data, MLflow and orchestration."""

    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    models_dir: Path = Path(os.getenv("MODELS_DIR", "models"))
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow_experiment: str = os.getenv(
        "MLFLOW_EXPERIMENT_NAME", "nyc-taxi-duration-academic"
    )
    random_state: int = 42
    train_ratio: float = float(os.getenv("TRAIN_RATIO", "0.8"))
    optuna_trials: int = int(os.getenv("OPTUNA_TRIALS", "15"))
    year: int = int(os.getenv("DATA_YEAR", "2023"))
    month: int = int(os.getenv("DATA_MONTH", "1"))
    min_duration_minutes: float = 1.0
    max_duration_minutes: float = 60.0
    scheduled_cron: str = os.getenv("PREFECT_CRON", "0 */6 * * *")


SETTINGS = Settings()
