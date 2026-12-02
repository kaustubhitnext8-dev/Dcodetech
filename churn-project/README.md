# End-to-End Telecom Customer Churn Prediction (MLOps)

Production-style customer churn prediction system built with **scikit-learn**, **imbalanced-learn (SMOTE)**, **XGBoost**, **Optuna**, **SHAP**, **MLflow**, **FastAPI**, **pytest**, and **Docker**.

## Project Structure

```text
churn-project/
├── data/
│   └── task2_churn.csv             # Raw telecom churn dataset (7,000 customers)
├── notebooks/
│   ├── EDA.ipynb                   # Exploratory data analysis & feature checks
│   └── build_eda_notebook.py
├── src/
│   ├── preprocess.py               # Cleaning, stratified 70/15/15 split, FeatureEngineer, ColumnTransformer
│   ├── train.py                    # 6 baseline/imbalance runs, Optuna 35-trial CV, MLflow registry, SHAP
│   ├── evaluate.py                 # Metrics, PR/calibration curves, profit threshold sweep, SHAP plots
│   ├── generate_report.py          # 2-page PDF model report & MLflow comparison visual
│   └── drift_report.py             # Bonus KS/PSI/Chi-square drift report against simulated drifted batch
├── app/
│   ├── main.py                     # FastAPI service (/health, /predict) with SHAP reason explanations
│   └── schemas.py                  # Pydantic input/output validation schemas
├── tests/
│   └── test_api.py                 # 8 pytest cases (valid, invalid, edge cases)
├── plots/                          # Generated Optuna, evaluation, profit, and SHAP PNGs
├── models/                         # Serialized best pipeline (.joblib) & metadata JSON
├── artifacts/                      # Model comparison CSV, threshold profit curve, drift JSON
├── reports/
│   ├── model_report.pdf            # 2-page executive & technical model report
│   ├── mlflow_experiment_comparison.png
│   └── drift_report.html           # Bonus data drift HTML report
├── .github/workflows/ci.yml        # Bonus GitHub Actions CI workflow (pytest + docker build)
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup Instructions

```bash
cd churn-project
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Train, Tune, Track & Evaluate

Runs leakage-free preprocessing, compares Logistic Regression, Random Forest, and XGBoost across Class Weights vs. SMOTE, tunes XGBoost via 35 Optuna 5-fold stratified CV trials (`seed=42`), logs all runs/artifacts to `mlflow.db`, registers `telecom-churn-xgb` (`@production`), optimizes business profit threshold on validation data, and evaluates **once** on the held-out test set:

```bash
python -m src.train
python -m src.generate_report
python -m src.drift_report
```

To inspect the MLflow UI locally:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Key Results Summary

- **Held-Out Test Metrics (`n = 1,050`, threshold `t* = 0.26`):**
  - **ROC-AUC:** `0.8242` | **PR-AUC:** `0.4859` (5-fold CV PR-AUC: `0.5818`)
  - **Recall:** `94.69%` | **Precision:** `31.61%` | **F1:** `0.4740`
  - **Expected Campaign Profit:** `1,373,500` (using contact cost = 500, saved customer value = 8,000)
- **Top 5 Global SHAP Drivers:**
  1. `Contract_Month-to-month` (`0.6930`)
  2. `tenure` (`0.3287`)
  3. `MonthlyCharges` (`0.2667`)
  4. `charges_per_tenure_month` (`0.2627`, engineered feature)
  5. `PaymentMethod_Electronic check` (`0.1217`)

## Run FastAPI Service & Tests

```bash
# Run unit & API validation tests (loads saved pipeline or MLflow @production)
pytest tests/ -v

# Start local API server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "TotalCharges": 268.5
  }'
```

## Run with Docker

```bash
docker build -t telecom-churn-api .
docker run -p 8000:8000 telecom-churn-api
```

Then visit `http://localhost:8000/docs` or `http://localhost:8000/health`.
