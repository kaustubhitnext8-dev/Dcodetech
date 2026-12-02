"""Generate churn-project/notebooks/EDA.ipynb programmatically."""

from pathlib import Path
import nbformat as nbf


def build_eda_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(
        """
# Task 2 (Hard): Telecom Customer Churn — Exploratory Data Analysis

This notebook explores `data/task2_churn.csv` (7,000 telecom customers) prior to model training:
- Audits data types, blank strings in `TotalCharges`, missing `MonthlyCharges`, and target class imbalance.
- Examines churn drivers across contract type, tenure, internet service, payment method, and monthly charges.
- Validates the domain features engineered inside `src/preprocess.py`.
"""
    )

    code(
        """
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120

PROJECT_DIR = Path("..").resolve()
sys.path.insert(0, str(PROJECT_DIR))

from src.preprocess import FeatureEngineer, load_and_clean_raw

raw_df = pd.read_csv(PROJECT_DIR / "data" / "task2_churn.csv")
print("Raw shape:", raw_df.shape)
display(raw_df.head())
print("\\nRaw dtypes:")
print(raw_df.dtypes)
print("\\nRaw explicit nulls:")
print(raw_df.isna().sum())
print("\\nBlank/whitespace strings per object column:")
for col in raw_df.select_dtypes(include="object").columns:
    blanks = (raw_df[col].astype(str).str.strip() == "").sum()
    if blanks:
        print(f"  {col}: {blanks}")
"""
    )

    md("### 1. Target Imbalance & Cleaned Numeric Summary")

    code(
        """
X, y = load_and_clean_raw(PROJECT_DIR / "data" / "task2_churn.csv")
df = X.copy()
df["Churn"] = y

churn_counts = df["Churn"].value_counts().sort_index()
churn_pct = df["Churn"].value_counts(normalize=True).sort_index() * 100
print(f"Non-Churn (0): {churn_counts[0]:,} ({churn_pct[0]:.2f}%)")
print(f"Churn     (1): {churn_counts[1]:,} ({churn_pct[1]:.2f}%)")

fig, ax = plt.subplots(figsize=(6, 3.8))
bars = ax.bar(["No Churn (0)", "Churn (1)"], churn_counts.values, color=["#2A9D8F", "#E76F51"])
for bar, pct in zip(bars, churn_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80, f"{int(bar.get_height()):,}\\n({pct:.1f}%)", ha="center")
ax.set_title("Customer Churn Class Distribution (7,000 Customers)")
ax.set_ylabel("Customer Count")
ax.set_ylim(0, churn_counts.max() * 1.18)
plt.tight_layout()
plt.show()

display(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2))
"""
    )

    md("### 2. Churn Rate by Key Categorical Features (Contract, InternetService, PaymentMethod, Support)")

    code(
        """
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]
for ax, col in zip(axes.flat, cols):
    rates = df.groupby(col)["Churn"].agg(["mean", "count"]).reset_index()
    rates["churn_pct"] = rates["mean"] * 100
    rates = rates.sort_values("churn_pct", ascending=False)
    sns.barplot(data=rates, x=col, y="churn_pct", color="#1B4965", ax=ax)
    for i, row in enumerate(rates.itertuples()):
        ax.text(i, row.churn_pct + 0.8, f"{row.churn_pct:.1f}%\\n(n={row.count})", ha="center", fontsize=8.5)
    ax.set_title(f"Churn Rate by {col}")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, rates["churn_pct"].max() * 1.25)
    ax.tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.show()
"""
    )

    md("### 3. Tenure & Monthly Charges Distribution by Churn Status")

    code(
        """
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, common_norm=False, palette=["#2A9D8F", "#E76F51"], ax=axes[0])
axes[0].set_title("Tenure Distribution by Churn Status")
axes[0].set_xlabel("Tenure (Months)")

sns.kdeplot(data=df.dropna(subset=["MonthlyCharges"]), x="MonthlyCharges", hue="Churn", fill=True, common_norm=False, palette=["#2A9D8F", "#E76F51"], ax=axes[1])
axes[1].set_title("Monthly Charges Distribution by Churn Status")
axes[1].set_xlabel("Monthly Charges")

plt.tight_layout()
plt.show()
"""
    )

    md("### 4. Engineered Features Verification (Leakage-Free Row Transforms)")

    code(
        """
fe = FeatureEngineer()
df_eng = fe.transform(X)
df_eng["Churn"] = y

print("Engineered feature preview:")
display(df_eng[["tenure", "MonthlyCharges", "TotalCharges", "charges_per_tenure_month", "charge_delta_ratio", "has_support", "num_addon_services", "tenure_group"]].head(8))

print("\\nChurn rate by tenure_group:")
display(df_eng.groupby("tenure_group")["Churn"].agg(["count", lambda s: round(s.mean()*100, 2)]).rename(columns={"<lambda_0>": "churn_pct"}))

print("\\nChurn rate by has_support:")
display(df_eng.groupby("has_support")["Churn"].agg(["count", lambda s: round(s.mean()*100, 2)]).rename(columns={"<lambda_0>": "churn_pct"}))
"""
    )

    nb["cells"] = cells
    out_path = Path(__file__).resolve().parent / "EDA.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated notebook: {out_path}")


if __name__ == "__main__":
    build_eda_notebook()
