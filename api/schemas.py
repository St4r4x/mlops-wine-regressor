from pydantic import BaseModel, Field


class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float
    wine_type: int = Field(..., ge=0, le=1, description="0 = red, 1 = white")


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
