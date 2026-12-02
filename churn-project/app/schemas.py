"""Pydantic request and response schemas for the Churn Prediction API."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Validated customer record matching raw feature inputs."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 3,
                "PhoneService": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 89.5,
                "TotalCharges": 268.5,
            }
        }
    )

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=1, le=120, description="Months with the telecom provider (1-120).")
    PhoneService: Literal["Yes", "No"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No"]
    TechSupport: Literal["Yes", "No"]
    StreamingTV: Literal["Yes", "No"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer",
        "Credit card",
    ]
    MonthlyCharges: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    TotalCharges: Optional[float] = Field(default=None, ge=0.0, le=100000.0)


class PredictionResponse(BaseModel):
    """Prediction response with probability, decision label, and SHAP-based reasons."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_label: Literal["Churn", "No Churn"]
    predicted_class: Literal[0, 1]
    threshold_used: float
    top_reasons: List[str]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_source: str
    threshold: float
