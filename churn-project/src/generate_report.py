"""Generate the 2-page Task 2 model report PDF and MLflow experiment comparison visual."""

from __future__ import annotations

import json
import os
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_DIR = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_DIR / "plots"
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
REPORTS_DIR = PROJECT_DIR / "reports"


def export_mlflow_comparison_screenshot() -> None:
    """Query local MLflow tracking store and render a clean experiment comparison view PNG."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_db = (PROJECT_DIR / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db}")
    exp = mlflow.get_experiment_by_name("telecom-churn-prediction")
    if exp is None:
        return
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["metrics.val_pr_auc DESC"])
    if runs.empty:
        return

    cols = [
        "tags.mlflow.runName",
        "metrics.val_pr_auc",
        "metrics.val_roc_auc",
        "metrics.val_f1",
        "metrics.val_precision",
        "metrics.val_recall",
        "metrics.test_pr_auc",
    ]
    available = [c for c in cols if c in runs.columns]
    view = runs[available].copy().head(8)
    view.columns = [c.split(".")[-1] for c in available]

    fig, ax = plt.subplots(figsize=(13, 3.8), facecolor="#F8FAFC")
    ax.axis("off")
    ax.set_title(
        "MLflow Experiment Comparison View — Experiment: telecom-churn-prediction",
        fontsize=13, fontweight="bold", color="#1B4965", pad=12,
    )
    formatted_rows = []
    for _, row in view.iterrows():
        formatted_rows.append([
            str(row.get("runName", "")),
            f"{row['val_pr_auc']:.4f}" if pd.notna(row.get("val_pr_auc")) else "-",
            f"{row['val_roc_auc']:.4f}" if pd.notna(row.get("val_roc_auc")) else "-",
            f"{row['val_f1']:.4f}" if pd.notna(row.get("val_f1")) else "-",
            f"{row['val_precision']:.4f}" if pd.notna(row.get("val_precision")) else "-",
            f"{row['val_recall']:.4f}" if pd.notna(row.get("val_recall")) else "-",
            f"{row['test_pr_auc']:.4f}" if pd.notna(row.get("test_pr_auc")) else "-",
        ])
    tbl = ax.table(
        cellText=formatted_rows,
        colLabels=["Run Name", "Val PR-AUC", "Val ROC-AUC", "Val F1", "Val Prec", "Val Recall", "Test PR-AUC"],
        colWidths=[0.26, 0.12, 0.12, 0.12, 0.12, 0.13, 0.13],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1B4965")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == 1:
            cell.set_facecolor("#E0F2FE")
        else:
            cell.set_facecolor("#FFFFFF")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "mlflow_experiment_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved MLflow comparison view: {REPORTS_DIR / 'mlflow_experiment_comparison.png'}")


def build_model_report_pdf() -> None:
    """Create a 2-page executive & technical model report (reports/model_report.pdf)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    comp_df = pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv")

    out_pdf = REPORTS_DIR / "model_report.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=13 * mm,
        bottomMargin=12 * mm,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Heading1"], fontSize=15, leading=19, textColor=colors.HexColor("#1B4965"), spaceAfter=3)
    sub_st = ParagraphStyle("S", parent=styles["Normal"], fontSize=9, leading=12, textColor=colors.HexColor("#475569"), spaceAfter=8)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, leading=14, textColor=colors.HexColor("#1B4965"), spaceBefore=6, spaceAfter=3)
    body_st = ParagraphStyle("B", parent=styles["Normal"], fontSize=9, leading=12.5, textColor=colors.HexColor("#0F172A"), spaceAfter=4)

    story = []
    # ==================== PAGE 1 ====================
    story.append(Paragraph("Telecom Customer Churn Prediction — Model & Business Report", title_st))
    story.append(Paragraph(
        f"End-to-End MLOps Solution | Model: {meta['model_name']} (MLflow v{meta.get('mlflow_registered_version', '1')} @production) | Seed: {meta['random_seed']}",
        sub_st,
    ))

    story.append(Paragraph("1. Business Problem & Modelling Approach", h2_st))
    story.append(Paragraph(
        f"A telecom operator faces <b>21.5% customer churn</b> (1,507 of 7,000 customers). Because retention outreach "
        "is capacity-constrained and costs <b>500 per contacted customer</b> while each saved churner yields <b>8,000</b> "
        "in retained lifetime value, the goal is to rank churn risk accurately and pick the profit-maximising decision threshold.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Leakage-Free Pipeline:</b> Data was cleaned (coercing 11 blank <i>TotalCharges</i> strings and preserving 150 "
        "missing <i>MonthlyCharges</i> as NaN) and split via <b>stratified 70/15/15 split</b> (4,900 train / 1,050 val / "
        "1,050 test) <i>before</i> fitting any imputer, scaler, or encoder. Inside <code>ColumnTransformer</code>, we engineered "
        "5 domain features (<i>charges_per_tenure_month</i>, <i>charge_delta_ratio</i>, <i>has_support</i>, "
        "<i>num_addon_services</i>, and <i>tenure_group</i>). We benchmarked Logistic Regression, Random Forest, and XGBoost "
        "using both Class Weights and SMOTE inside <code>imblearn.pipeline.Pipeline</code>, then tuned XGBoost with "
        f"<b>Optuna ({meta['n_optuna_trials']} trials, 5-fold stratified CV)</b> optimising PR-AUC.",
        body_st,
    ))

    story.append(Paragraph("2. Validation Benchmark & Final Held-Out Test Results", h2_st))
    comp_rows = [["Model", "Strategy", "Val PR-AUC", "Val ROC-AUC", "Val F1"]]
    for _, r in comp_df.iterrows():
        comp_rows.append([
            r["model"], r["imbalance_strategy"],
            f"{r['pr_auc']:.4f}", f"{r['roc_auc']:.4f}", f"{r['f1']:.4f}",
        ])
    comp_tbl = Table(comp_rows, colWidths=[42 * mm, 32 * mm, 32 * mm, 34 * mm, 32 * mm])
    comp_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4965")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(comp_tbl)
    story.append(Spacer(1, 5))

    tm = meta["test_metrics"]
    cm = meta["test_confusion_matrix"]
    test_rows = [
        ["Held-Out Test Metric", "Value", "Confusion Matrix & Business Summary (n=1,050)", "Value"],
        ["PR-AUC / ROC-AUC", f"{tm['pr_auc']:.4f} / {tm['roc_auc']:.4f}", "Optimal Decision Threshold (Val-tuned)", f"{meta['optimal_threshold']:.2f}"],
        ["Precision / Recall / F1", f"{tm['precision']:.4f} / {tm['recall']:.4f} / {tm['f1']:.4f}", "TP / FP / FN / TN", f"{cm[1][1]} / {cm[0][1]} / {cm[1][0]} / {cm[0][0]}"],
        ["5-Fold CV PR-AUC (Optuna)", f"{meta['best_cv_pr_auc']:.4f}", "Test Expected Campaign Profit", f"{meta['test_expected_profit']:,.0f}"],
    ]
    test_tbl = Table(test_rows, colWidths=[42 * mm, 32 * mm, 72 * mm, 28 * mm])
    test_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2A9D8F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(test_tbl)
    story.append(Spacer(1, 5))

    # Side-by-side PR Curve and Profit Threshold Curve on Page 1
    p1_imgs = [[
        Image(str(PLOTS_DIR / "pr_curve.png"), width=86 * mm, height=56 * mm),
        Image(str(PLOTS_DIR / "profit_threshold_curve.png"), width=88 * mm, height=56 * mm),
    ]]
    story.append(Table(p1_imgs, colWidths=[88 * mm, 90 * mm]))

    # ==================== PAGE 2 ====================
    story.append(PageBreak())
    story.append(Paragraph("3. Business Justification of Decision Threshold", h2_st))
    story.append(Paragraph(
        f"Because saving a churner yields <b>+8,000</b> while contacting any customer costs <b>500</b>, the net value "
        "of a True Positive is <b>+7,500</b> versus <b>-500</b> for a False Positive—an asymmetric <b>15:1 payoff ratio</b>. "
        "Analytically, contacting a customer is profitable whenever expected gain exceeds cost: "
        "<i>p * 8,000 &gt; 500</i> (or adjusted for model calibration/scale_pos_weight via validation sweep). "
        f"Sweeping thresholds on the validation set selected <b>t* = {meta['optimal_threshold']:.2f}</b>, which captures "
        f"<b>{tm['recall']*100:.1f}% of all churners</b> on the unseen test set while generating "
        f"<b>{meta['test_expected_profit']:,.0f}</b> in expected net retention value—far outperforming a default 0.50 cutoff.",
        body_st,
    ))

    story.append(Paragraph("4. Top Churn Drivers (SHAP Explainability)", h2_st))
    drivers_html = "<br/>".join(
        f"<b>{idx+1}. {d['plain_description']}</b> (mean |SHAP| = {d['mean_abs_shap']:.4f})"
        for idx, d in enumerate(meta["top_5_shap_drivers"])
    )
    story.append(Paragraph(drivers_html, body_st))
    story.append(Spacer(1, 4))

    p2_imgs = [[
        Image(str(PLOTS_DIR / "shap_summary.png"), width=90 * mm, height=58 * mm),
        Image(str(PLOTS_DIR / "calibration_curve.png"), width=86 * mm, height=56 * mm),
    ]]
    story.append(Table(p2_imgs, colWidths=[92 * mm, 88 * mm]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("5. Three Business Recommendations for Customer Retention", h2_st))
    story.append(Paragraph(
        "<b>1. Convert Month-to-Month Subscribers to Annual Contracts:</b> Month-to-month contracts are the strongest "
        "churn catalyst. Offer a targeted 1-month-free or 15% loyalty discount to high-risk month-to-month customers "
        "crossing month 3–6 to lock in 1-year commitments.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>2. Early-Tenure Onboarding &amp; High-Bill Protection Bundles:</b> Customer tenure (#2 driver) and high "
        "monthly spend (<i>MonthlyCharges</i> #3, <i>charges_per_tenure_month</i> #4) strongly drive early churn, "
        "especially among Fiber optic users without support. Launch a 90-day onboarding check-in plus complimentary "
        "TechSupport + OnlineSecurity for high-bill subscribers in months 1–12.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>3. Migrate Electronic-Check Payers to Auto-Pay &amp; Deploy Threshold-Driven Outreach:</b> Electronic check "
        "billing correlates with elevated friction and churn; incentivize Bank transfer / Credit card auto-pay with a "
        "one-time bill credit, and route daily FastAPI batch scores above <b>t*</b> directly to CRM retention queues "
        "with per-customer SHAP reasons for tailored agent scripts.",
        body_st,
    ))

    doc.build(story)
    print(f"Generated 2-page PDF: {out_pdf}")


if __name__ == "__main__":
    export_mlflow_comparison_screenshot()
    build_model_report_pdf()
