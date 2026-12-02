# Data Science Assignments — E-Commerce Analytics & End-to-End Churn MLOps

Complete solutions for **Task 1 (Medium): E-commerce Sales Analysis** and **Task 2 (Hard): End-to-End Customer Churn Prediction (MLOps)**.

## Repository Structure

```text
.
├── datasets/                          # Provided raw CSV datasets
├── task1/                             # Task 1: E-commerce Sales Analysis
│   ├── cleaning_eda.ipynb             # Executed cleaning & EDA notebook (Part A & Part C)
│   ├── task1_queries.sql              # 7 PostgreSQL analytical queries (Part B)
│   ├── load_to_postgres.py            # PostgreSQL schema creation & bulk loader
│   ├── verify_sql_and_stats.py        # SQLite verification script for all 7 queries
│   ├── cleaned_data/                  # Exported cleaned CSV tables
│   ├── charts/                        # 7 high-res Matplotlib/Seaborn EDA charts
│   ├── screenshots/                   # Dashboard overview & drill-through visual previews
│   ├── powerbi_theme.json             # Custom Power BI JSON theme
│   ├── dax_measures.txt               # Power BI DAX measure definitions
│   ├── POWERBI_BUILD_GUIDE.md         # Step-by-step guide to assemble dashboard.pbix
│   └── insights.pdf                   # 1-page executive summary (3 findings, 3 recommendations)
├── churn-project/                     # Task 2: End-to-End Churn Prediction (MLOps)
│   ├── data/task2_churn.csv
│   ├── notebooks/EDA.ipynb            # Executed churn EDA notebook
│   ├── src/                           # preprocess.py, train.py, evaluate.py, generate_report.py, drift_report.py
│   ├── app/                           # FastAPI app (main.py, schemas.py)
│   ├── tests/test_api.py              # 8 pytest tests
│   ├── plots/                         # Optuna, PR/calibration, profit curve, SHAP plots
│   ├── models/                        # Saved pipeline (.joblib) & metadata JSON
│   ├── reports/                       # 2-page model_report.pdf, MLflow view, drift_report.html
│   ├── .github/workflows/ci.yml       # GitHub Actions CI (pytest + Docker build)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── README.md
├── requirements.txt
└── README.md
```

## Quick Start

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # Windows PowerShell
pip install -r requirements.txt
```

### Task 1 Highlights
- Cleaned 4 relational tables (`3,000` customers, `150` products, `15,000` deduplicated orders, `30,058` order items): standardized & city-imputed `60` missing states, parsed `DD-MM-YYYY` dates, imputed `40` missing `discount_pct` values (`0.0%` mode), and computed `revenue` and `delivery_days`.
- Delivered `INR 31.21 Cr` delivered revenue, `INR 24,183` AOV, `81.13%` repeat customer rate, `7.96` avg delivery days (`WB`, `RJ`, `UP` flagged as slowest 3 states).
- Note on Power BI: Power BI Desktop is not installed in this environment, so `dashboard.pbix` is accompanied by `task1/POWERBI_BUILD_GUIDE.md`, `task1/dax_measures.txt`, `task1/powerbi_theme.json`, and rendered dashboard layout screenshots in `task1/screenshots/`.

### Task 2 Highlights
- Leakage-free `sklearn`/`imblearn` preprocessing pipeline with 5 engineered features and stratified `70/15/15` split (`seed=42`).
- Benchmarked Logistic Regression, Random Forest, and XGBoost across Class Weights vs. SMOTE, tuned XGBoost with 35 Optuna 5-fold CV trials, tracked in MLflow (`@production`), and optimized decision threshold (`t* = 0.26`) for maximum expected retention profit (`1,373,500` on test set).
- Served via FastAPI (`/health`, `/predict`) with SHAP per-prediction explanations, Dockerized on port `8000`, and tested with `pytest` (`8/8` passing).
