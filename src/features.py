"""Feature engineering module."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from prefect import get_run_logger, task
from sklearn.feature_extraction import DictVectorizer

CATEGORICAL = ["PULocationID", "DOLocationID"]
NUMERICAL = ["trip_distance"]


@task(name="create_features")
def create_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> Tuple:
    """Build sparse matrices using DictVectorizer for tabular ML workflows."""
    logger = get_run_logger()

    train_data = train_df.copy()
    val_data = val_df.copy()
    train_data[CATEGORICAL] = train_data[CATEGORICAL].astype(str)
    val_data[CATEGORICAL] = val_data[CATEGORICAL].astype(str)

    train_dicts = train_data[CATEGORICAL + NUMERICAL].to_dict(orient="records")
    val_dicts = val_data[CATEGORICAL + NUMERICAL].to_dict(orient="records")

    # DictVectorizer is used because it keeps the preprocessing simple and reproducible.
    dv = DictVectorizer()
    X_train = dv.fit_transform(train_dicts)
    X_val = dv.transform(val_dicts)
    y_train = train_data["duration"].values
    y_val = val_data["duration"].values

    logger.info(
        "Feature matrix sizes -> X_train: %s | X_val: %s", X_train.shape, X_val.shape
    )
    return X_train, X_val, y_train, y_val, dv
