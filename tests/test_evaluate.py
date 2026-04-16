import pytest

from src.evaluate import select_best


def test_select_best_picks_lowest_rmse():
    results = [
        {"run_id": "a", "run_name": "model_a", "metrics": {"rmse": 0.80, "mae": 0.5}},
        {"run_id": "b", "run_name": "model_b", "metrics": {"rmse": 0.50, "mae": 0.4}},
        {"run_id": "c", "run_name": "model_c", "metrics": {"rmse": 0.90, "mae": 0.6}},
    ]
    best = select_best(results)
    assert best["run_id"] == "b"
    assert best["metrics"]["rmse"] == 0.50


def test_select_best_single_result():
    results = [{"run_id": "x", "run_name": "only", "metrics": {"rmse": 0.7, "mae": 0.5}}]
    assert select_best(results)["run_id"] == "x"


def test_select_best_raises_on_empty():
    with pytest.raises((ValueError, IndexError)):
        select_best([])
