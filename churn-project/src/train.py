"""End-to-end training pipeline: model comparison, Optuna tuning, MLflow logging & registry, SHAP, and final test evaluation."""

from __future__ import annotations

import json
import os
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline as SkPipeline
from xgboost import XGBClassifier

from src.evaluate import (
    compute_classification_metrics,
    find_optimal_profit_threshold,
    generate_shap_artifacts,
    plot_evaluation_curves,
)
from src.preprocess import (
    RANDOM_SEED,
    build_preprocessor_steps,
    get_feature_names,
    load_and_clean_raw,
    stratified_split,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "task2_churn.csv"
PLOTS_DIR = PROJECT_DIR / "plots"
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
REGISTERED_MODEL_NAME = "telecom-churn-xgb"
EXPERIMENT_NAME = "telecom-churn-prediction"


def build_candidate_pipeline(model_name: str, strategy: str, scale_pos_weight: float) -> Any:
    """Construct a leakage-free pipeline for a given model and imbalance strategy."""
    prep_steps = build_preprocessor_steps()

    if model_name == "LogisticRegression":
        clf = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
            class_weight="balanced" if strategy == "ClassWeight" else None,
        )
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            class_weight="balanced" if strategy == "ClassWeight" else None,
        )
    elif model_name == "XGBoost":
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            scale_pos_weight=scale_pos_weight if strategy == "ClassWeight" else 1.0,
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    if strategy == "SMOTE":
        return ImbPipeline(
            steps=[
                *prep_steps,
                ("smote", SMOTE(random_state=RANDOM_SEED)),
                ("classifier", clf),
            ]
        )
    return SkPipeline(
        steps=[
            *prep_steps,
            ("classifier", clf),
        ]
    )


def plot_optuna_diagnostics(study: optuna.Study, plots_dir: Path) -> None:
    """Plot Optuna optimisation history and hyperparameter importance with matplotlib."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    trials_df = study.trials_dataframe()
    completed = trials_df[trials_df["state"] == "COMPLETE"].copy()

    # 1. Optimisation history
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.scatter(completed["number"], completed["value"], color="#5FA8D3", alpha=0.8, label="Trial PR-AUC")
    best_so_far = completed["value"].cummax()
    ax.plot(completed["number"], best_so_far, color="#1B4965", linewidth=2.2, label="Best PR-AUC")
    ax.set_title("Optuna Hyperparameter Optimisation History (5-Fold CV PR-AUC)")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("CV PR-AUC")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "optuna_history.png", dpi=150)
    plt.close(fig)

    # 2. Parameter importance
    importances = optuna.importance.get_param_importances(study)
    imp_df = pd.DataFrame(
        {"parameter": list(importances.keys()), "importance": list(importances.values())}
    ).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(imp_df["parameter"], imp_df["importance"], color="#2A9D8F")
    ax.set_title("Optuna Hyperparameter Importance (fANOVA)")
    ax.set_xlabel("Relative Importance")
    plt.tight_layout()
    fig.savefig(plots_dir / "optuna_param_importance.png", dpi=150)
    plt.close(fig)


def run_training(n_trials: int = 35) -> Dict[str, Any]:
    """Execute full training, tuning, MLflow logging, SHAP explainability, and test evaluation."""
    np.random.seed(RANDOM_SEED)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Configure local SQLite MLflow tracking URI so Model Registry works cleanly
    tracking_db = (PROJECT_DIR / "mlflow.db").as_posix()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{tracking_db}")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # 1. Load & stratified 70/15/15 split BEFORE any fitting
    X, y = load_and_clean_raw(DATA_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    base_scale_pos_weight = neg_count / max(pos_count, 1)
    print(
        f"Split sizes -> Train: {len(X_train)} ({y_train.mean():.2%} churn) | "
        f"Val: {len(X_val)} ({y_val.mean():.2%}) | Test: {len(X_test)} ({y_test.mean():.2%})"
    )

    # 2. Compare LogisticRegression, RandomForest, XGBoost with ClassWeight vs SMOTE
    comparison_rows = []
    for model_name in ["LogisticRegression", "RandomForest", "XGBoost"]:
        for strategy in ["ClassWeight", "SMOTE"]:
            run_name = f"{model_name}_{strategy}"
            with mlflow.start_run(run_name=run_name):
                pipe = build_candidate_pipeline(model_name, strategy, base_scale_pos_weight)
                pipe.fit(X_train, y_train)
                val_prob = pipe.predict_proba(X_val)[:, 1]
                metrics = compute_classification_metrics(y_val, val_prob, threshold=0.5)

                mlflow.log_params({"model": model_name, "imbalance_strategy": strategy, "seed": RANDOM_SEED})
                mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
                mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")

                comparison_rows.append(
                    {"model": model_name, "imbalance_strategy": strategy, **metrics}
                )
                print(
                    f"[Baseline] {run_name:28s} | Val PR-AUC={metrics['pr_auc']:.4f} | "
                    f"ROC-AUC={metrics['roc_auc']:.4f} | F1={metrics['f1']:.4f}"
                )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("pr_auc", ascending=False)
    comparison_path = ARTIFACTS_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    # 3. Optuna tuning for XGBoost (5-fold stratified CV on training set, optimising PR-AUC)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, max(base_scale_pos_weight * 1.5, 2.0)
            ),
        }
        pipe = SkPipeline(
            steps=[
                *build_preprocessor_steps(),
                (
                    "classifier",
                    XGBClassifier(
                        **params,
                        eval_metric="aucpr",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1)
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"\n[Optuna] Best 5-Fold CV PR-AUC: {study.best_value:.4f}")
    print(f"[Optuna] Best Params: {study.best_params}")

    plot_optuna_diagnostics(study, PLOTS_DIR)

    # Fit best tuned XGBoost pipeline on training set
    best_pipe = SkPipeline(
        steps=[
            *build_preprocessor_steps(),
            (
                "classifier",
                XGBClassifier(
                    **study.best_params,
                    eval_metric="aucpr",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    best_pipe.fit(X_train, y_train)

    # 4. Select profit-maximising threshold on VALIDATION set (no test leakage)
    y_val_prob = best_pipe.predict_proba(X_val)[:, 1]
    val_metrics_default = compute_classification_metrics(y_val, y_val_prob, threshold=0.5)
    best_threshold, val_best_profit, threshold_curve_df = find_optimal_profit_threshold(
        y_val.values,
        y_val_prob,
        save_plot_path=PLOTS_DIR / "profit_threshold_curve.png",
    )
    threshold_curve_df.to_csv(ARTIFACTS_DIR / "threshold_profit_curve.csv", index=False)
    val_metrics_opt = compute_classification_metrics(y_val, y_val_prob, threshold=best_threshold)
    print(
        f"[Threshold] Optimal Val Threshold = {best_threshold:.2f} | "
        f"Val Profit = {val_best_profit:,.0f} | Val F1 = {val_metrics_opt['f1']:.4f}"
    )

    # 5. Evaluate ONCE on held-out TEST set at the very end
    y_test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_eval = plot_evaluation_curves(y_test.values, y_test_prob, best_threshold, PLOTS_DIR)
    test_metrics = test_eval["test_metrics"]
    print(
        f"[TEST FINAL] PR-AUC={test_metrics['pr_auc']:.4f} | ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"Precision={test_metrics['precision']:.4f} | Recall={test_metrics['recall']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | Test Profit={test_eval['test_expected_profit']:,.0f}"
    )

    # 6. SHAP Explainability
    feature_names = get_feature_names(best_pipe)
    shap_summary = generate_shap_artifacts(
        best_pipe, X_test, y_test, y_test_prob, feature_names, PLOTS_DIR
    )

    # 7. Save serialized pipeline & metadata
    pipeline_path = MODELS_DIR / "best_churn_pipeline.joblib"
    joblib.dump(best_pipe, pipeline_path)

    metadata = {
        "model_name": REGISTERED_MODEL_NAME,
        "random_seed": RANDOM_SEED,
        "n_optuna_trials": n_trials,
        "best_params": study.best_params,
        "best_cv_pr_auc": float(study.best_value),
        "optimal_threshold": best_threshold,
        "val_best_profit": val_best_profit,
        "val_metrics_at_05": val_metrics_default,
        "val_metrics_at_opt_threshold": val_metrics_opt,
        "test_metrics": test_metrics,
        "test_confusion_matrix": test_eval["confusion_matrix"],
        "test_expected_profit": test_eval["test_expected_profit"],
        "feature_names": feature_names,
        "top_5_shap_drivers": shap_summary["top_5_drivers"],
        "shap_examples": {
            "churner_prob": shap_summary["churner_example_prob"],
            "non_churner_prob": shap_summary["non_churner_example_prob"],
        },
        "split_counts": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
    }

    # 8. Log final tuned model, metrics, plots, and register in MLflow Model Registry
    with mlflow.start_run(run_name="XGBoost_Optuna_Tuned_Final") as final_run:
        mlflow.log_params({**study.best_params, "optimal_threshold": best_threshold, "n_trials": n_trials})
        mlflow.log_metric("cv_pr_auc", float(study.best_value))
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics_opt.items()})
        mlflow.log_metric("val_expected_profit", val_best_profit)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metric("test_expected_profit", test_eval["test_expected_profit"])

        for plot_file in sorted(PLOTS_DIR.glob("*.png")):
            mlflow.log_artifact(str(plot_file), artifact_path="plots")
        mlflow.log_artifact(str(comparison_path), artifact_path="artifacts")

        signature = infer_signature(X_train.head(5), best_pipe.predict_proba(X_train.head(5))[:, 1])
        model_info = mlflow.sklearn.log_model(
            best_pipe,
            name="model",
            signature=signature,
            serialization_format="cloudpickle",
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        metadata["mlflow_run_id"] = final_run.info.run_id
        metadata["mlflow_model_uri"] = model_info.model_uri

    # Assign Production alias in MLflow Model Registry
    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    latest_version = max(versions, key=lambda v: int(v.version)).version
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "production", latest_version)
    metadata["mlflow_registered_version"] = str(latest_version)
    metadata["mlflow_alias"] = "production"

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nRegistered {REGISTERED_MODEL_NAME} v{latest_version} with alias @production.")
    return metadata


if __name__ == "__main__":
    run_training(n_trials=35)
