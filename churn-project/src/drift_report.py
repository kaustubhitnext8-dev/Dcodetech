"""Bonus data drift report comparing training data against a simulated drifted production batch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.preprocess import RANDOM_SEED, load_and_clean_raw, stratified_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "task2_churn.csv"
REPORTS_DIR = PROJECT_DIR / "reports"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected, quantiles))
    if len(bin_edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def simulate_drifted_batch(reference_df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Simulate realistic production drift: inflation price hike, newer customers, more month-to-month."""
    rng = np.random.default_rng(seed)
    drifted = reference_df.sample(n=1000, replace=False, random_state=seed).copy().reset_index(drop=True)

    # Numeric drift: +18% monthly price inflation, shorter average tenure (-35%)
    drifted["MonthlyCharges"] = (drifted["MonthlyCharges"] * rng.uniform(1.12, 1.25, size=len(drifted))).round(2)
    drifted["tenure"] = np.maximum(1, (drifted["tenure"] * rng.uniform(0.50, 0.80, size=len(drifted))).astype(int))
    drifted["TotalCharges"] = (drifted["MonthlyCharges"] * drifted["tenure"]).round(2)

    # Categorical drift: shift contracts toward Month-to-month and Fiber optic
    mask_m2m = rng.random(len(drifted)) < 0.45
    drifted.loc[mask_m2m, "Contract"] = "Month-to-month"
    mask_fiber = rng.random(len(drifted)) < 0.35
    drifted.loc[mask_fiber, "InternetService"] = "Fiber optic"
    return drifted


def generate_drift_report() -> Dict[str, Any]:
    """Compare reference training split against simulated drifted batch and write HTML + JSON."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X, _ = load_and_clean_raw(DATA_PATH)
    X_train, _, _, _, _, _ = stratified_split(X, pd.Series(np.zeros(len(X))))
    drifted_batch = simulate_drifted_batch(X_train)

    numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    rows = []
    for col in numeric_cols:
        ref_vals = pd.to_numeric(X_train[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(drifted_batch[col], errors="coerce").dropna().values
        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        psi = compute_psi(ref_vals, cur_vals)
        drifted_flag = bool(p_val < 0.01 or psi > 0.2)
        rows.append(
            {
                "feature": col,
                "type": "numeric",
                "test": "KS + PSI",
                "statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 6),
                "psi": round(psi, 4),
                "drift_detected": drifted_flag,
            }
        )

    for col in categorical_cols:
        ref_counts = X_train[col].value_counts()
        cur_counts = drifted_batch[col].value_counts()
        cats = sorted(set(ref_counts.index).union(set(cur_counts.index)))
        contingency = np.array(
            [[ref_counts.get(c, 0) for c in cats], [cur_counts.get(c, 0) for c in cats]]
        )
        chi2, p_val, _, _ = chi2_contingency(contingency)
        drifted_flag = bool(p_val < 0.01)
        rows.append(
            {
                "feature": col,
                "type": "categorical",
                "test": "Chi-Square",
                "statistic": round(float(chi2), 4),
                "p_value": round(float(p_val), 6),
                "psi": None,
                "drift_detected": drifted_flag,
            }
        )

    report_df = pd.DataFrame(rows)
    drifted_count = int(report_df["drift_detected"].sum())
    summary = {
        "reference_rows": int(len(X_train)),
        "current_rows": int(len(drifted_batch)),
        "total_features": int(len(report_df)),
        "drifted_features": drifted_count,
        "dataset_drift_detected": drifted_count >= 3,
        "features": rows,
    }

    with open(ARTIFACTS_DIR / "drift_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    table_rows_html = "\n".join(
        f"<tr style='background:{'#FEF2F2' if r['drift_detected'] else '#F0FDF4'}'>"
        f"<td>{r['feature']}</td><td>{r['type']}</td><td>{r['test']}</td>"
        f"<td>{r['statistic']}</td><td>{r['p_value']}</td>"
        f"<td>{'' if r['psi'] is None else r['psi']}</td>"
        f"<td><strong>{'DRIFT' if r['drift_detected'] else 'OK'}</strong></td></tr>"
        for r in rows
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Telecom Churn Data Drift Report</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #0F172A; background: #F8FAFC; }}
  .card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 20px; margin-bottom: 20px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 8px 12px; text-align: left; }}
  th {{ background: #1B4965; color: #FFFFFF; }}
</style>
</head>
<body>
  <h1>Data Drift Monitoring Report (Training vs. Simulated Production Batch)</h1>
  <div class="card">
    <p><strong>Reference Sample:</strong> {len(X_train):,} training rows |
       <strong>Current Batch:</strong> {len(drifted_batch):,} rows |
       <strong>Features Drifted:</strong> {drifted_count} / {len(report_df)} |
       <strong>Overall Dataset Drift:</strong> {'DETECTED' if summary['dataset_drift_detected'] else 'NONE'}</p>
    <p>Simulated drift scenario: +12% to +25% MonthlyCharges inflation, shorter tenure (-20% to -50%), and higher Month-to-month / Fiber optic acquisition mix.</p>
  </div>
  <div class="card">
    <table>
      <thead><tr><th>Feature</th><th>Type</th><th>Test</th><th>Statistic</th><th>p-value</th><th>PSI</th><th>Status</th></tr></thead>
      <tbody>{table_rows_html}</tbody>
    </table>
  </div>
</body>
</html>"""
    with open(REPORTS_DIR / "drift_report.html", "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Drift report generated: {drifted_count}/{len(report_df)} features drifted.")
    return summary


if __name__ == "__main__":
    generate_drift_report()
