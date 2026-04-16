import os

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import preprocess, save_splits


@pytest.fixture
def config(tmp_path):
    return {
        "data": {"processed_dir": str(tmp_path / "processed")},
        "model": {
            "features": [
                "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
                "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
                "pH", "sulphates", "alcohol", "wine_type",
            ],
            "target": "quality",
            "seed": 42,
            "val_split": 0.2,
        },
    }


@pytest.fixture
def sample_df(config):
    rng = np.random.default_rng(0)
    n = 200
    features = config["model"]["features"]
    df = pd.DataFrame({f: rng.uniform(0, 10, n) for f in features})
    df["wine_type"] = rng.integers(0, 2, n)
    # quality bins: low(3-5), medium(6-7), high(8-9) — need at least 1 of each for stratify
    df["quality"] = np.concatenate([
        rng.uniform(3, 5.5, 60),   # low
        rng.uniform(5.5, 7.5, 100),  # medium
        rng.uniform(7.5, 9, 40),   # high
    ])
    return df


def test_preprocess_split_sizes(sample_df, config):
    train, test, _ = preprocess(sample_df, config)
    total = len(sample_df.drop_duplicates())
    assert len(train) + len(test) == total
    assert abs(len(test) / total - 0.2) < 0.05


def test_preprocess_features_are_scaled(sample_df, config):
    train, _, _ = preprocess(sample_df, config)
    features = config["model"]["features"]
    means = train[features].mean()
    stds = train[features].std()
    assert all(abs(means) < 1.0), f"Means not near zero: {means}"
    assert all(abs(stds - 1.0) < 0.5), f"Stds not near 1: {stds}"


def test_preprocess_no_missing_values(sample_df, config):
    # Introduce some NaN values
    sample_df.loc[0:5, "fixed_acidity"] = float("nan")
    train, test, _ = preprocess(sample_df, config)
    assert not train.isnull().any().any()
    assert not test.isnull().any().any()


def test_save_splits_creates_files(sample_df, config):
    train, test, scaler = preprocess(sample_df, config)
    paths = save_splits(train, test, scaler, config)
    assert os.path.exists(paths["train"])
    assert os.path.exists(paths["test"])
    assert os.path.exists(paths["scaler"])
    # verify parquet is readable
    loaded = pd.read_parquet(paths["train"])
    assert len(loaded) == len(train)
