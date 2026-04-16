"""
Ingestion module: download, merge, validate, and hash the UCI Wine Quality dataset.
"""
import hashlib
import os
import urllib.request

import pandas as pd
import yaml

EXPECTED_RAW_COLUMNS = {
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "pH", "sulphates", "alcohol", "quality",
}


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _download_if_missing(url: str, dest_path: str) -> None:
    if not os.path.exists(dest_path):
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        urllib.request.urlretrieve(url, dest_path)


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize UCI column names: strip whitespace, replace spaces with underscores."""
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df


def _validate_schema(df: pd.DataFrame, name: str) -> None:
    actual = set(df.columns)
    missing = EXPECTED_RAW_COLUMNS - actual
    if missing:
        raise ValueError(f"{name} wine CSV missing columns: {missing}")


def load_raw(config: dict) -> pd.DataFrame:
    raw_dir = config["data"]["raw_dir"]
    red_path = os.path.join(raw_dir, "winequality-red.csv")
    white_path = os.path.join(raw_dir, "winequality-white.csv")

    _download_if_missing(config["data"]["red_url"], red_path)
    _download_if_missing(config["data"]["white_url"], white_path)

    red = _rename_columns(pd.read_csv(red_path, sep=";"))
    white = _rename_columns(pd.read_csv(white_path, sep=";"))

    _validate_schema(red, "red")
    _validate_schema(white, "white")

    red["wine_type"] = 0
    white["wine_type"] = 1

    return pd.concat([red, white], ignore_index=True)


def save_combined(df: pd.DataFrame, config: dict) -> str:
    raw_dir = config["data"]["raw_dir"]
    os.makedirs(raw_dir, exist_ok=True)
    out_path = os.path.join(raw_dir, config["data"]["combined_filename"])
    df.to_csv(out_path, index=False)
    return out_path


def md5_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def run(config: dict) -> tuple[pd.DataFrame, str]:
    df = load_raw(config)
    path = save_combined(df, config)
    return df, md5_hash(path)
