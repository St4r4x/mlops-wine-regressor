import hashlib
import os

import pandas as pd
import pytest

from src.ingestion import _validate_schema, md5_hash, EXPECTED_RAW_COLUMNS


def _make_valid_df():
    return pd.DataFrame({col: [1.0, 2.0] for col in EXPECTED_RAW_COLUMNS})


def test_validate_schema_passes_with_correct_columns():
    _validate_schema(_make_valid_df(), "red")  # must not raise


def test_validate_schema_raises_on_missing_column():
    bad = _make_valid_df().drop(columns=["pH"])
    with pytest.raises(ValueError, match="missing columns"):
        _validate_schema(bad, "red")


def test_md5_hash_is_deterministic(tmp_path):
    f = tmp_path / "test.csv"
    f.write_text("a,b\n1,2\n")
    assert md5_hash(str(f)) == md5_hash(str(f))
    assert len(md5_hash(str(f))) == 32


def test_md5_hash_changes_with_content(tmp_path):
    f1 = tmp_path / "f1.csv"
    f2 = tmp_path / "f2.csv"
    f1.write_text("a,b\n1,2\n")
    f2.write_text("a,b\n3,4\n")
    assert md5_hash(str(f1)) != md5_hash(str(f2))
