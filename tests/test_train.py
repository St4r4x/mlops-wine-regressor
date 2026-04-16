import numpy as np
import pandas as pd
import pytest
import mlflow

from src.train import compute_metrics, MODELS


@pytest.fixture(autouse=True)
def mlflow_tmp(tmp_path):
    mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
    mlflow.set_experiment("test_exp")
    yield


@pytest.fixture
def config(tmp_path):
    return {
        "model": {
            "features": ["f1", "f2", "f3"],
            "target": "quality",
            "seed": 42,
        },
        "mlflow": {
            "tracking_uri": str(tmp_path / "mlruns"),
            "experiment_name": "test_exp",
        },
    }


@pytest.fixture
def small_data():
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame({
        "f1": rng.random(n),
        "f2": rng.random(n),
        "f3": rng.random(n),
        "quality": rng.uniform(3, 9, n),
    })
    return df.iloc[:80], df.iloc[80:]


def test_compute_metrics_perfect_prediction():
    y = np.array([5.0, 6.0, 7.0])
    m = compute_metrics(y, y)
    assert m["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert m["mae"] == pytest.approx(0.0, abs=1e-9)
    assert m["r2"] == pytest.approx(1.0, abs=1e-9)


def test_compute_metrics_keys():
    y_true = np.array([5.0, 6.0, 7.0])
    y_pred = np.array([5.1, 5.9, 7.2])
    assert set(compute_metrics(y_true, y_pred).keys()) == {"rmse", "mae", "r2"}


def test_all_model_keys_defined():
    assert set(MODELS.keys()) == {"lr_baseline", "rf_100_trees", "lgbm_default"}


def test_models_are_callable():
    for name, fn in MODELS.items():
        model = fn(42)
        assert hasattr(model, "fit"), f"{name} model has no .fit()"
        assert hasattr(model, "predict"), f"{name} model has no .predict()"
