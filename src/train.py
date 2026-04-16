"""
Training module: train 3 models and log each as a separate MLflow run.
"""
import time

import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODELS = {
    "lr_baseline": lambda seed: Ridge(alpha=1.0),
    "rf_100_trees": lambda seed: RandomForestRegressor(n_estimators=100, random_state=seed),
    "lgbm_default": lambda seed: lgb.LGBMRegressor(random_state=seed, verbose=-1),
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _train_one(
    run_name: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict,
    dataset_hash: str,
) -> dict:
    features = config["model"]["features"]
    seed = config["model"]["seed"]

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("model_name", run_name)
        mlflow.log_param("seed", seed)
        mlflow.log_param("dataset_hash", dataset_hash)
        mlflow.log_params(model.get_params())

        model.fit(X_train[features], y_train)

        start = time.perf_counter()
        y_pred = model.predict(X_test[features])
        latency_ms = (time.perf_counter() - start) / len(y_test) * 1000

        metrics = compute_metrics(y_test.values, y_pred)
        metrics["latency_ms_per_sample"] = round(latency_ms, 4)
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(model, artifact_path="model")

        print(
            f"[{run_name}] RMSE={metrics['rmse']:.4f} "
            f"MAE={metrics['mae']:.4f} R²={metrics['r2']:.4f}"
        )

        return {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "metrics": metrics,
        }


def run_all(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: dict,
    dataset_hash: str,
) -> list[dict]:
    features = config["model"]["features"]
    target = config["model"]["target"]
    seed = config["model"]["seed"]

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    results = []
    for run_name, model_fn in MODELS.items():
        result = _train_one(
            run_name=run_name,
            model=model_fn(seed),
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=config,
            dataset_hash=dataset_hash,
        )
        results.append(result)

    return results
