import pytest
from pydantic import ValidationError

from api.schemas import WineFeatures, PredictionResponse

VALID_INPUT = {
    "fixed_acidity": 7.4,
    "volatile_acidity": 0.70,
    "citric_acid": 0.0,
    "residual_sugar": 1.9,
    "chlorides": 0.076,
    "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4,
    "wine_type": 0,
}


def test_wine_features_valid_input():
    f = WineFeatures(**VALID_INPUT)
    assert f.wine_type == 0
    assert f.alcohol == 9.4


def test_wine_features_rejects_invalid_wine_type():
    bad = {**VALID_INPUT, "wine_type": 5}
    with pytest.raises(ValidationError):
        WineFeatures(**bad)


def test_wine_features_rejects_missing_field():
    bad = {k: v for k, v in VALID_INPUT.items() if k != "pH"}
    with pytest.raises(ValidationError):
        WineFeatures(**bad)


def test_prediction_response_fields():
    r = PredictionResponse(prediction=5.8, model_version="3")
    assert r.prediction == 5.8
    assert r.model_version == "3"
