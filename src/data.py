"""Data ingestion and validation tasks."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from prefect import get_run_logger, task

from src.config import SETTINGS

SOURCE_TEMPLATE = "https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_{year}-{month:02d}.parquet"


@task(name="download_data", retries=2, retry_delay_seconds=10)
def download_data(year: int, month: int) -> pd.DataFrame:
    """Download taxi data directly from NYC TLC public parquet files."""
    logger = get_run_logger()
    url = SOURCE_TEMPLATE.format(year=year, month=month)
    logger.info("Downloading dataset from %s", url)
    df = pd.read_parquet(url)
    logger.info("Rows downloaded: %s", len(df))
    return df


@task(name="validate_data")
def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema and business constraints before model training."""
    logger = get_run_logger()

    required_columns = [
        "lpep_pickup_datetime",
        "lpep_dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
    ]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Trip duration is the prediction target from the course use case.
    df = df.copy()
    df["duration"] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    df = df[
        (df["duration"] >= SETTINGS.min_duration_minutes)
        & (df["duration"] <= SETTINGS.max_duration_minutes)
    ]

    null_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
    logger.info("Validated rows: %s | Null percentage: %.2f%%", len(df), null_pct)
    return df


@task(name="split_data")
def split_data(
    df: pd.DataFrame, train_ratio: float = SETTINGS.train_ratio
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a temporal split to reduce leakage in time-dependent taxi data."""
    if not 0.6 <= train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0.6 and 1.0")

    # Sorting by pickup datetime makes the split closer to production behavior.
    sorted_df = df.sort_values("lpep_pickup_datetime").reset_index(drop=True)
    split_idx = int(len(sorted_df) * train_ratio)

    train_df = sorted_df.iloc[:split_idx].copy()
    val_df = sorted_df.iloc[split_idx:].copy()

    logger = get_run_logger()
    logger.info(
        "Temporal split completed with ratio %.2f -> train: %s | val: %s",
        train_ratio,
        len(train_df),
        len(val_df),
    )
    return train_df, val_df
