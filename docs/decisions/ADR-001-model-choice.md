# ADR-001: Model Choice — Lightweight Tabular Models

## Context

This project demonstrates MLOps maturity on the UCI Wine Quality dataset (12 features, ~6,500 rows, regression task: predict quality score 3–9). Model complexity is explicitly a non-goal — the focus is on pipeline reproducibility and lifecycle management.

## Options

**A — Deep learning (e.g. MLP, TabNet)**
- Higher potential accuracy
- Heavier dependencies (PyTorch/TensorFlow)
- Slower training, harder to introspect
- Overkill for 12-feature tabular regression

**B — Lightweight scikit-learn + LightGBM**
- Ridge Regression: fast, interpretable baseline
- Random Forest: non-linear, robust to outliers
- LightGBM: fast gradient boosting, strong tabular performance
- All natively supported by `mlflow.sklearn.log_model`
- Full pipeline runs in under 2 minutes on CPU

## Decision

Option B. Lightweight models maximize traceability and reproducibility without adding training infrastructure complexity. This aligns with the project spec: "This project is not about building the best model. It is about building the cleanest, most reproducible ML system possible."

## Consequences

- Expected R² ceiling: ~0.36 on wine quality (label noise inherent in subjective quality scores)
- Model artifacts are small (<5MB), easy to version and serve
- If higher accuracy is needed, LightGBM hyperparameter tuning is the natural next step
- Baseline results: Ridge RMSE=0.758, RF RMSE=0.716 (best), LightGBM RMSE=0.725
