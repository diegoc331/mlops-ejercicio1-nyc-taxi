"""Model optimization and training with MLflow tracking."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Tuple

import mlflow
import optuna
import xgboost as xgb
from prefect import get_run_logger, task
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import root_mean_squared_error

from src.config import SETTINGS


def setup_mlflow() -> None:
    """Configure MLflow tracking and experiment."""
    mlflow.set_tracking_uri(SETTINGS.mlflow_tracking_uri)
    mlflow.set_experiment(SETTINGS.mlflow_experiment)


@task(name="optimize_hyperparameters")
def optimize_hyperparameters(X_train, y_train, X_val, y_val) -> Dict:
    """Optimize XGBoost hyperparameters and track each trial in MLflow."""
    logger = get_run_logger()

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 1.0),
            "objective": "reg:squarederror",
            "seed": SETTINGS.random_state,
        }

        # Nested runs keep a clean relation between the main run and each trial.
        with mlflow.start_run(nested=True, run_name=f"optuna_trial_{trial.number}"):
            mlflow.log_params(params)
            booster = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=120,
                evals=[(dval, "validation")],
                early_stopping_rounds=15,
                verbose_eval=False,
            )
            predictions = booster.predict(dval)
            rmse = root_mean_squared_error(y_val, predictions)
            mlflow.log_metric("rmse", rmse)
            mlflow.set_tag("phase", "hyperparameter_optimization")
            mlflow.set_tag("trial_number", str(trial.number))
            return rmse

    study = optuna.create_study(
        direction="minimize", study_name="xgboost_taxi_duration"
    )
    study.optimize(objective, n_trials=SETTINGS.optuna_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params["objective"] = "reg:squarederror"
    best_params["seed"] = SETTINGS.random_state
    logger.info("Best RMSE after optimization: %.4f", study.best_value)
    return best_params


@task(name="train_model")
def train_model(
    X_train,
    y_train,
    X_val,
    y_val,
    dv: DictVectorizer,
    best_params: Dict,
) -> Tuple[str, float]:
    """Train final model with best hyperparameters and register artifacts in MLflow."""
    logger = get_run_logger()

    models_dir = Path(SETTINGS.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    with mlflow.start_run(run_name="final_model_training", nested=True) as run:
        mlflow.log_params(best_params)
        mlflow.set_tag("phase", "final_training")
        booster = xgb.train(
            params=best_params,
            dtrain=dtrain,
            num_boost_round=200,
            evals=[(dval, "validation")],
            early_stopping_rounds=20,
            verbose_eval=False,
        )

        predictions = booster.predict(dval)
        rmse = root_mean_squared_error(y_val, predictions)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("train_rows", int(X_train.shape[0]))
        mlflow.log_metric("val_rows", int(X_val.shape[0]))

        model_path = models_dir / "xgboost_model.json"
        dv_path = models_dir / "dict_vectorizer.pkl"
        booster.save_model(model_path)
        with dv_path.open("wb") as f_out:
            pickle.dump(dv, f_out)

        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(dv_path), artifact_path="preprocessor")

    logger.info("Final model trained and logged with RMSE %.4f", rmse)
    return run.info.run_id, rmse
