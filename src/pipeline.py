"""Prefect flow for the academic MLOps exercise."""

from __future__ import annotations

import mlflow
from prefect import flow, get_run_logger

from src.config import SETTINGS
from src.data import download_data, split_data, validate_data
from src.features import create_features
from src.modeling import optimize_hyperparameters, setup_mlflow, train_model


@flow(name="nyc_taxi_duration_prediction")
def duration_prediction_flow(
    year: int = SETTINGS.year,
    month: int = SETTINGS.month,
    train_ratio: float = SETTINGS.train_ratio,
) -> str:
    """Run end-to-end pipeline with technical order and traceability."""
    logger = get_run_logger()

    setup_mlflow()
    raw_df = download_data(year=year, month=month)
    clean_df = validate_data(raw_df)
    train_df, val_df = split_data(clean_df, train_ratio=train_ratio)
    X_train, X_val, y_train, y_val, dv = create_features(train_df, val_df)

    # MLflow logging starts before model training to capture optimization trials first.
    with mlflow.start_run(run_name="pipeline_parent_run"):
        best_params = optimize_hyperparameters(X_train, y_train, X_val, y_val)
        run_id, rmse = train_model(X_train, y_train, X_val, y_val, dv, best_params)

    logger.info("Pipeline finished. Final run_id=%s | RMSE=%.4f", run_id, rmse)
    return run_id
