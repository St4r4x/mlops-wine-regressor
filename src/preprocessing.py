"""
Preprocessing module: clean, scale, and split the combined wine dataset.
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    features = config["model"]["features"]
    target = config["model"]["target"]
    seed = config["model"]["seed"]
    val_split = config["model"]["val_split"]

    df = df.drop_duplicates().copy()

    # Fill missing with column median (numeric features only)
    for col in features:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Stratify on binned quality so both splits have all quality tiers
    bins = [0, 5.5, 7.5, 10]
    labels = ["low", "medium", "high"]
    df["_quality_bin"] = pd.cut(df[target], bins=bins, labels=labels)

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=val_split,
        random_state=seed,
        stratify=df["_quality_bin"],
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)

    train = X_train_scaled.copy()
    train[target] = y_train.values
    test = X_test_scaled.copy()
    test[target] = y_test.values

    return train, test, scaler


def save_splits(train: pd.DataFrame, test: pd.DataFrame, scaler: StandardScaler, config: dict) -> dict:
    processed_dir = config["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    train_path = os.path.join(processed_dir, "train.parquet")
    test_path = os.path.join(processed_dir, "test.parquet")
    scaler_path = os.path.join(processed_dir, "scaler.pkl")

    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    return {"train": train_path, "test": test_path, "scaler": scaler_path}


def run(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler, dict]:
    train, test, scaler = preprocess(df, config)
    paths = save_splits(train, test, scaler, config)
    return train, test, scaler, paths
