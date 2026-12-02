"""Evaluation metrics, business profit threshold selection, plots, and SHAP explainability."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

CONTACT_COST = 500.0
SAVED_CUSTOMER_VALUE = 8000.0

PLAIN_ENGLISH_LABELS = {
    "Contract_Month-to-month": "Month-to-month contract (no long-term lock-in)",
    "Contract_Two year": "Two-year contract commitment",
    "Contract_One year": "One-year contract commitment",
    "tenure": "Customer tenure (months with company)",
    "InternetService_Fiber optic": "Fiber optic internet service",
    "InternetService_DSL": "DSL internet service",
    "InternetService_No": "No internet service",
    "OnlineSecurity_No": "No online security add-on",
    "OnlineSecurity_Yes": "Active online security add-on",
    "TechSupport_No": "No tech support add-on",
    "TechSupport_Yes": "Active tech support add-on",
    "PaymentMethod_Electronic check": "Paying via electronic check",
    "MonthlyCharges": "Monthly bill amount",
    "TotalCharges": "Cumulative total charges",
    "charges_per_tenure_month": "Average monthly spend over tenure",
    "charge_delta_ratio": "Recent monthly bill shift vs. historical average",
    "has_support": "Has OnlineSecurity or TechSupport",
    "num_addon_services": "Number of bundled add-on services",
    "PaperlessBilling_Yes": "Enrolled in paperless billing",
    "SeniorCitizen": "Senior citizen indicator",
    "Partner_No": "No partner on account",
    "Dependents_No": "No dependents on account",
    "tenure_group_0-12m": "New customer (0-12 months tenure)",
}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute Precision, Recall, F1, ROC-AUC, and PR-AUC at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def compute_expected_profit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    contact_cost: float = CONTACT_COST,
    saved_value: float = SAVED_CUSTOMER_VALUE,
) -> float:
    """Calculate expected retention campaign profit relative to no intervention.

    Every flagged customer (TP + FP) incurs contact_cost (500).
    Every true churner flagged (TP) yields saved_value (8,000).
    Expected Profit = TP * 8,000 - (TP + FP) * 500 = TP * 7,500 - FP * 500.
    """
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    return float(tp * saved_value - (tp + fp) * contact_cost)


def find_optimal_profit_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    save_plot_path: Path | None = None,
) -> Tuple[float, float, pd.DataFrame]:
    """Sweep probability thresholds on validation data to maximize expected profit."""
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
    rows = []
    for t in thresholds:
        y_pred = (y_val_prob >= t).astype(int)
        tp = int(np.sum((y_pred == 1) & (y_val == 1)))
        fp = int(np.sum((y_pred == 1) & (y_val == 0)))
        profit = tp * SAVED_CUSTOMER_VALUE - (tp + fp) * CONTACT_COST
        rows.append(
            {
                "threshold": float(t),
                "contacts": tp + fp,
                "true_positives": tp,
                "false_positives": fp,
                "precision": float(precision_score(y_val, y_pred, zero_division=0)),
                "recall": float(recall_score(y_val, y_pred, zero_division=0)),
                "f1": float(f1_score(y_val, y_pred, zero_division=0)),
                "expected_profit": float(profit),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_idx = curve_df["expected_profit"].idxmax()
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    best_profit = float(curve_df.loc[best_idx, "expected_profit"])

    if save_plot_path is not None:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.plot(curve_df["threshold"], curve_df["expected_profit"] / 1e5, color="#1B4965", linewidth=2.2)
        ax.axvline(
            best_threshold,
            color="#E76F51",
            linestyle="--",
            linewidth=1.8,
            label=f"Optimal Threshold = {best_threshold:.2f} (Profit = {best_profit:,.0f})",
        )
        ax.set_title("Expected Retention Campaign Profit vs. Probability Threshold (Validation Set)")
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Expected Profit (Lakhs)")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(save_plot_path, dpi=150)
        plt.close(fig)

    return best_threshold, best_profit, curve_df


def plot_evaluation_curves(
    y_test: np.ndarray,
    y_test_prob: np.ndarray,
    threshold: float,
    plots_dir: Path,
) -> Dict[str, Any]:
    """Generate PR curve, calibration curve, and confusion matrix on the held-out test set."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_test_prob)
    pr_auc = average_precision_score(y_test, y_test_prob)
    baseline = float(np.mean(y_test))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(recall, precision, color="#1B4965", linewidth=2.2, label=f"Tuned XGBoost (PR-AUC = {pr_auc:.4f})")
    ax.axhline(baseline, color="#64748B", linestyle="--", label=f"No-Skill Baseline ({baseline:.3f})")
    ax.set_title("Precision-Recall Curve (Held-Out Test Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "pr_curve.png", dpi=150)
    plt.close(fig)

    # 2. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, y_test_prob, n_bins=10, strategy="uniform")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(prob_pred, prob_true, marker="o", linewidth=2, color="#2A9D8F", label="Tuned XGBoost")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", label="Perfectly Calibrated")
    ax.set_title("Calibration Curve (Reliability Diagram - Test Set)")
    ax.set_xlabel("Mean Predicted Churn Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # 3. Confusion Matrix at Optimal Business Threshold
    y_pred = (y_test_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Stay (0)", "Predicted Churn (1)"],
        yticklabels=["Actual Stay (0)", "Actual Churn (1)"],
        ax=ax,
    )
    ax.set_title(f"Test Confusion Matrix (Threshold = {threshold:.2f})")
    plt.tight_layout()
    fig.savefig(plots_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return {
        "confusion_matrix": cm.tolist(),
        "test_metrics": compute_classification_metrics(y_test, y_test_prob, threshold),
        "test_expected_profit": compute_expected_profit(y_test, y_test_prob, threshold),
    }


def generate_shap_artifacts(
    fitted_pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_test_prob: np.ndarray,
    feature_names: list[str],
    plots_dir: Path,
) -> Dict[str, Any]:
    """Generate global SHAP summary/bar plots and 2 individual waterfall plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    model = fitted_pipeline.named_steps["classifier"]

    X_test_trans = fitted_pipeline[:-1].transform(X_test)
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test_df)

    # 1. Global SHAP summary beeswarm plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values.values, X_test_df, max_display=15, show=False)
    plt.title("Global SHAP Feature Impact (Beeswarm)")
    plt.tight_layout()
    plt.savefig(plots_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Global SHAP bar plot
    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(shap_values.values, X_test_df, plot_type="bar", max_display=15, show=False)
    plt.title("Top Churn Drivers (Mean |SHAP Value|)")
    plt.tight_layout()
    plt.savefig(plots_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Top 5 features globally
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:5]
    top_5 = [
        {
            "feature": feature_names[i],
            "plain_description": PLAIN_ENGLISH_LABELS.get(feature_names[i], feature_names[i]),
            "mean_abs_shap": round(float(mean_abs_shap[i]), 4),
        }
        for i in top_idx
    ]

    # 3. Individual waterfall plot: high-confidence true churner
    churner_candidates = np.where(y_test.values == 1)[0]
    churner_idx = int(churner_candidates[np.argmax(y_test_prob[churner_candidates])])

    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(shap_values[churner_idx], max_display=10, show=False)
    plt.title(f"SHAP Waterfall - True Churner (Pred Prob = {y_test_prob[churner_idx]:.2%})")
    plt.tight_layout()
    plt.savefig(plots_dir / "shap_waterfall_churner.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Individual waterfall plot: confident non-churner
    non_churner_candidates = np.where(y_test.values == 0)[0]
    non_churner_idx = int(non_churner_candidates[np.argmin(y_test_prob[non_churner_candidates])])

    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(shap_values[non_churner_idx], max_display=10, show=False)
    plt.title(f"SHAP Waterfall - Retained Customer (Pred Prob = {y_test_prob[non_churner_idx]:.2%})")
    plt.tight_layout()
    plt.savefig(plots_dir / "shap_waterfall_non_churner.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "top_5_drivers": top_5,
        "churner_example_idx": churner_idx,
        "churner_example_prob": float(y_test_prob[churner_idx]),
        "non_churner_example_idx": non_churner_idx,
        "non_churner_example_prob": float(y_test_prob[non_churner_idx]),
    }


def format_top_reasons(
    shap_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> list[str]:
    """Convert a single sample's SHAP vector into top human-readable churn drivers."""
    idx_sorted = np.argsort(np.abs(shap_row))[::-1][:top_k]
    reasons = []
    for idx in idx_sorted:
        fname = feature_names[idx]
        val = float(shap_row[idx])
        label = PLAIN_ENGLISH_LABELS.get(fname, fname.replace("_", " "))
        direction = "increases" if val > 0 else "decreases"
        reasons.append(f"{label} ({direction} churn risk, SHAP={val:+.3f})")
    return reasons
