"""Pytest suite for Churn Prediction FastAPI endpoints (valid, invalid, and edge cases)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def valid_payload() -> dict:
    return {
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


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert 0.0 < data["threshold"] < 1.0


def test_predict_valid_high_risk_customer(client: TestClient):
    resp = client.post("/predict", json=valid_payload())
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["churn_label"] in ("Churn", "No Churn")
    assert data["predicted_class"] in (0, 1)
    assert len(data["top_reasons"]) == 3


def test_predict_valid_low_risk_loyal_customer(client: TestClient):
    payload = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 68,
        "PhoneService": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer",
        "MonthlyCharges": 55.0,
        "TotalCharges": 3740.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["churn_probability"] < 0.5
    assert data["churn_label"] == "No Churn"


def test_predict_invalid_contract_value_rejected(client: TestClient):
    payload = valid_payload()
    payload["Contract"] = "Lifetime"
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_invalid_negative_tenure_rejected(client: TestClient):
    payload = valid_payload()
    payload["tenure"] = 0
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_invalid_senior_citizen_value_rejected(client: TestClient):
    payload = valid_payload()
    payload["SeniorCitizen"] = 2
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_edge_case_missing_charges_imputed(client: TestClient):
    payload = valid_payload()
    payload["MonthlyCharges"] = None
    payload["TotalCharges"] = None
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert len(data["top_reasons"]) == 3


def test_predict_edge_case_max_tenure_boundary(client: TestClient):
    payload = valid_payload()
    payload["tenure"] = 120
    payload["MonthlyCharges"] = 120.0
    payload["TotalCharges"] = 14400.0
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
