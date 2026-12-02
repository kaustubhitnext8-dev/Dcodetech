"""Data cleaning, stratified splitting, feature engineering, and preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42

RAW_NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
RAW_CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "StreamingTV",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ENGINEERED_NUMERIC_COLS = [
    "charges_per_tenure_month",
    "charge_delta_ratio",
    "has_support",
    "num_addon_services",
]
ENGINEERED_CATEGORICAL_COLS = ["tenure_group"]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
ALL_CATEGORICAL_COLS = RAW_CATEGORICAL_COLS + ENGINEERED_CATEGORICAL_COLS


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise domain feature engineering transformer (leakage-free).

    Adds:
        - charges_per_tenure_month: TotalCharges / max(tenure, 1)
        - charge_delta_ratio: (MonthlyCharges - avg_historical_charge) / max(MonthlyCharges, 1)
        - has_support: 1 if OnlineSecurity == 'Yes' or TechSupport == 'Yes' else 0
        - num_addon_services: count of active add-ons (OnlineSecurity, TechSupport, StreamingTV)
        - tenure_group: lifecycle bucket ('0-12m', '13-24m', '25-48m', '49m+')
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: ARG002
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")

        safe_tenure = np.maximum(df["tenure"].fillna(1), 1)
        avg_hist_charge = df["TotalCharges"] / safe_tenure

        df["charges_per_tenure_month"] = avg_hist_charge
        df["charge_delta_ratio"] = (df["MonthlyCharges"] - avg_hist_charge) / np.maximum(
            df["MonthlyCharges"], 1.0
        )
        df["has_support"] = (
            (df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")
        ).astype(int)
        df["num_addon_services"] = (
            (df["OnlineSecurity"] == "Yes").astype(int)
            + (df["TechSupport"] == "Yes").astype(int)
            + (df["StreamingTV"] == "Yes").astype(int)
        )
        df["tenure_group"] = pd.cut(
            df["tenure"].fillna(0),
            bins=[-1, 12, 24, 48, 1000],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(str)
        return df


def load_and_clean_raw(csv_path: str | Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Load raw churn CSV, fix TotalCharges dtype, drop customerID, and encode target."""
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
        errors="coerce",
    )
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").astype(int)

    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    return X, y


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Perform stratified 70/15/15 train/validation/test split before any fitting."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_relative = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_relative, stratify=y_temp, random_state=random_state
    )
    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_preprocessor_steps() -> list[tuple[str, object]]:
    """Return leakage-free preprocessing steps (compatible with both sklearn and imblearn Pipelines)."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_COLS),
            ("cat", categorical_transformer, ALL_CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return [
        ("feature_engineer", FeatureEngineer()),
        ("preprocessor", col_transformer),
    ]


def build_preprocessor() -> Pipeline:
    """Create leakage-free scikit-learn preprocessing pipeline."""
    return Pipeline(steps=build_preprocessor_steps())


def get_feature_names(pipeline_or_ct: Pipeline | ColumnTransformer) -> list[str]:
    """Extract clean feature names from a fitted pipeline or ColumnTransformer."""
    if hasattr(pipeline_or_ct, "named_steps"):
        ct: ColumnTransformer = pipeline_or_ct.named_steps["preprocessor"]
    else:
        ct = pipeline_or_ct
    return list(ct.get_feature_names_out())
