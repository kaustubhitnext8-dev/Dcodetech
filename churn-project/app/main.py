"""FastAPI service for end-to-end customer churn prediction and SHAP explanations."""

from __future__ import annotations

import json
import os
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import mlflow.sklearn
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException

from app.schemas import CustomerFeatures, HealthResponse, PredictionResponse
from src.evaluate import format_top_reasons
from src.preprocess import get_feature_names

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
DEFAULT_PIPELINE_PATH = MODELS_DIR / "best_churn_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

state: Dict[str, Any] = {
    "pipeline": None,
    "explainer": None,
    "feature_names": [],
    "threshold": 0.5,
    "model_source": "unloaded",
}


def load_model_and_metadata() -> None:
    """Load trained pipeline from MLflow Registry (if enabled) or local joblib artifact."""
    threshold = 0.5
    feature_names: list[str] = []
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        threshold = float(meta.get("optimal_threshold", 0.5))
        feature_names = list(meta.get("feature_names", []))

    pipeline = None
    model_source = "none"

    use_registry = os.getenv("USE_MLFLOW_REGISTRY", "0") == "1"
    tracking_db = PROJECT_DIR / "mlflow.db"
    if use_registry and tracking_db.exists():
        try:
            mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
            model_uri = os.getenv("MLFLOW_MODEL_URI", "models:/telecom-churn-xgb@production")
            pipeline = mlflow.sklearn.load_model(model_uri)
            model_source = f"mlflow:{model_uri}"
        except Exception:
            pipeline = None

    if pipeline is None:
        model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_PIPELINE_PATH)))
        if not model_path.exists():
            raise RuntimeError(f"Model artifact not found at {model_path}")
        pipeline = joblib.load(model_path)
        model_source = f"joblib:{model_path.name}"

    if not feature_names:
        feature_names = get_feature_names(pipeline)

    classifier = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier)

    state["pipeline"] = pipeline
    state["explainer"] = explainer
    state["feature_names"] = feature_names
    state["threshold"] = threshold
    state["model_source"] = model_source


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model_and_metadata()
    yield


app = FastAPI(
    title="Telecom Customer Churn Prediction API",
    version="1.0.0",
    description="Predicts customer churn probability using an Optuna-tuned XGBoost pipeline with SHAP explanations.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service and model readiness status."""
    return HealthResponse(
        status="ok" if state["pipeline"] is not None else "degraded",
        model_loaded=state["pipeline"] is not None,
        model_source=state["model_source"],
        threshold=state["threshold"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn probability, business-threshold label, and top 3 SHAP drivers."""
    pipeline = state.get("pipeline")
    explainer = state.get("explainer")
    if pipeline is None or explainer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    input_df = pd.DataFrame([customer.model_dump()])
    prob = float(pipeline.predict_proba(input_df)[0, 1])
    threshold = float(state["threshold"])
    pred_class = 1 if prob >= threshold else 0
    label = "Churn" if pred_class == 1 else "No Churn"

    transformed = pipeline[:-1].transform(input_df)
    shap_vals = explainer.shap_values(transformed)
    if isinstance(shap_vals, list):
        shap_row = shap_vals[1][0]
    else:
        shap_row = shap_vals[0]

    reasons = format_top_reasons(shap_row, state["feature_names"], top_k=3)
    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_label=label,
        predicted_class=pred_class,
        threshold_used=threshold,
        top_reasons=reasons,
    )
