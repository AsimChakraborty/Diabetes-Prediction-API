from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str = "ok"

class PredictRequest(BaseModel):
    Pregnancies: float = Field(..., ge=0)
    Glucose: float = Field(..., ge=0)
    BloodPressure: float = Field(..., ge=0)
    SkinThickness: float = Field(..., ge=0)
    Insulin: float = Field(..., ge=0)
    BMI: float = Field(..., ge=0)
    DiabetesPedigreeFunction: float = Field(..., ge=0)
    Age: float = Field(..., ge=0)

class PredictResponse(BaseModel):
    prediction: int
    result: str
    confidence: float

class MetricsResponse(BaseModel):
    per_model: dict
    best_model: dict
