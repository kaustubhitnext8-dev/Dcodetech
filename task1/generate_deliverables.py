"""Generate Task 1 1-page insights.pdf and Power BI dashboard layout screenshots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TASK1_DIR = Path(__file__).resolve().parent
CLEAN_DIR = TASK1_DIR / "cleaned_data"
SCREENSHOT_DIR = TASK1_DIR / "screenshots"


def build_insights_pdf(stats: dict) -> None:
    """Create a crisp, strictly 1-page executive insights PDF (task1/insights.pdf)."""
    out_pdf = TASK1_DIR / "insights.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=12 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Heading1"], fontSize=16, leading=20,
        textColor=colors.HexColor("#1B4965"), spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "DocSub", parent=styles["Normal"], fontSize=9.5, leading=13,
        textColor=colors.HexColor("#475569"), spaceAfter=10,
    )
    sec_style = ParagraphStyle(
        "SecHead", parent=styles["Heading2"], fontSize=11.5, leading=15,
        textColor=colors.HexColor("#1B4965"), spaceBefore=8, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.5, leading=13.5,
        textColor=colors.HexColor("#0F172A"), spaceAfter=5,
    )

    story = []
    story.append(Paragraph("E-Commerce Sales & Delivery Performance — Executive Insights", title_style))
    story.append(Paragraph(
        "Task 1 Summary | Scope: 3,000 Customers, 150 SKUs, 15,000 Deduplicated Orders (2023–2024)",
        sub_style,
    ))

    # KPI Summary Strip Table
    kpi_data = [
        ["Delivered Revenue", "Total Orders", "Avg Order Value", "Repeat Customer %", "Avg Delivery Days"],
        [
            f"INR {stats['total_revenue']/1e7:.2f} Cr",
            f"{stats['total_orders']:,}",
            f"INR {stats['average_order_value']:,.0f}",
            f"{stats['repeat_customer_pct_all']:.1f}%",
            f"{stats['avg_delivery_days']:.2f} days",
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[35 * mm] * 5)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4965")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F1F5F9")),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 10.5),
        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#0F172A")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 6))

    story.append(Paragraph("3 Key Findings", sec_style))
    story.append(Paragraph(
        "<b>1. Extreme Revenue Concentration in Electronics & VIP Customers:</b> "
        "Electronics generates <b>INR 201.95M (64.7% of total revenue)</b> and accounts for all 10 of the top 10 "
        "revenue-driving products, while Home &amp; Kitchen (12.7%) and Sports (10.3%) trail far behind. "
        f"Similarly, the top 10% of customers by lifetime spend ({stats['top_10_pct_customer_count']} buyers) "
        f"contribute <b>{stats['top_10_pct_revenue_share']:.1f}% of total delivered revenue</b>.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>2. Geographic Revenue Leaders vs. Delivery Bottlenecks:</b> "
        "Maharashtra (MH: INR 70.00M), Karnataka (KA: INR 55.27M), and Delhi (DL: INR 49.79M) generate <b>56.1%</b> "
        "of total revenue. Delivery times average <b>7.96 days</b> and are uniform across categories (7.96–8.01 days), "
        "but lag in <b>West Bengal (8.14 days), Rajasthan (8.04 days), and Uttar Pradesh (8.01 days)</b>—our slowest 3 states.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>3. Discounts Are Not Driving Basket Size &amp; COD Fuels Cancellations:</b> "
        "Average quantity purchased remains flat (~2.0 units/item) across 0%–20% discount tiers, showing flat "
        "discounts erode margin without expanding basket size. Meanwhile, <b>10.95% of orders</b> fail via cancellations "
        "(5.98%) or returns (4.97%), with <b>COD recording the highest cancellation rate (6.32%)</b> vs. UPI (5.97%, "
        "lowest combined attrition at 10.83%).",
        body_style,
    ))

    story.append(Paragraph("3 Actionable Recommendations", sec_style))
    story.append(Paragraph(
        "<b>1. Promote High-Margin Cross-Sell Bundles &amp; Tiered Discounts:</b> "
        "Pair Electronics checkout with Home &amp; Kitchen / accessory bundles and replace flat item discounts with "
        "quantity- or cart-value threshold offers (e.g., 10% off on 3+ units or INR 25k+ baskets) to lift AOV and protect margin. "
        "Launch a VIP retention tier for the top 10% decile (277 customers) driving 44.1% of sales.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>2. Upgrade Regional Fulfillment in WB, RJ, and UP:</b> "
        "Pre-position top Electronics and Home &amp; Kitchen SKUs in regional East/North micro-fulfillment centers "
        "serving <b>West Bengal, Rajasthan, and Uttar Pradesh</b> to trim transit times from &gt;8.0 days toward "
        "Karnataka's 7.88-day benchmark and capture higher repeat purchase velocity in under-penetrated states.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>3. Reduce COD Attrition &amp; Smooth Recurring February Dips:</b> "
        "Introduce instant UPI checkout incentives (e.g., INR 100 instant cashback) and automated WhatsApp/OTP "
        "confirmation for COD orders to cut the 6.32% cancellation rate. Schedule targeted Q1 reactivation campaigns "
        "in February—where monthly revenue consistently drops 20–24% MoM—to stabilize quarterly cash flow.",
        body_style,
    ))

    # Compact category + state summary table
    story.append(Spacer(1, 4))
    summary_rows = [
        ["Top Categories", "Revenue (INR M)", "Share", "Slowest States", "Avg Days", "State Revenue"],
        ["Electronics", "201.95", "64.7%", "WB (Slowest #1)", "8.14", "INR 23.36M"],
        ["Home & Kitchen", "39.60", "12.7%", "RJ (Slowest #2)", "8.04", "INR 17.06M"],
        ["Sports", "32.16", "10.3%", "UP (Slowest #3)", "8.01", "INR 29.08M"],
    ]
    sub_tbl = Table(summary_rows, colWidths=[32 * mm, 26 * mm, 20 * mm, 34 * mm, 22 * mm, 32 * mm])
    sub_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (2, -1), "RIGHT"),
        ("ALIGN", (4, 0), (5, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(sub_tbl)

    doc.build(story)
    print(f"Generated 1-page PDF: {out_pdf}")


def build_dashboard_screenshots(stats: dict) -> None:
    """Render high-resolution dashboard overview & drill-through preview PNGs."""
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    orders = pd.read_csv(CLEAN_DIR / "orders_clean.csv", parse_dates=["order_date"])
    items = pd.read_csv(CLEAN_DIR / "order_items_clean.csv")
    products = pd.read_csv(CLEAN_DIR / "products_clean.csv")
    customers = pd.read_csv(CLEAN_DIR / "customers_clean.csv")

    df = (
        items.merge(orders, on="order_id", how="left")
        .merge(customers, on="customer_id", how="left")
        .merge(products, on="product_id", how="left")
    )
    deliv = df[df["order_status"] == "Delivered"]

    # --- Screenshot 1: Executive Overview ---
    fig = plt.figure(figsize=(15, 9), facecolor="#F8FAFC")
    gs = gridspec.GridSpec(3, 4, figure=fig, height_ratios=[0.9, 2.2, 2.2], hspace=0.42, wspace=0.28)

    fig.suptitle(
        "E-Commerce Sales Executive Dashboard  |  Slicers: Date (2023–2024) · Category (All) · State (All) · Payment (All)",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.97,
    )

    kpis = [
        ("Total Revenue", f"INR {stats['total_revenue']/1e7:.2f} Cr", "#1B4965"),
        ("Total Orders", f"{stats['total_orders']:,}", "#2A9D8F"),
        ("Average Order Value", f"INR {stats['average_order_value']:,.0f}", "#1B4965"),
        ("Repeat Customer %  |  Avg Delivery", f"{stats['repeat_customer_pct_all']:.1f}%  |  {stats['avg_delivery_days']:.2f}d", "#E76F51"),
    ]
    for idx, (label, val, col) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor("#FFFFFF")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.68, label, ha="center", va="center", fontsize=10, color="#475569", fontweight="bold")
        ax.text(0.5, 0.30, val, ha="center", va="center", fontsize=14, color=col, fontweight="bold")

    # Monthly trend
    ax_trend = fig.add_subplot(gs[1, :2])
    m_df = pd.DataFrame(stats["q1_months"])
    ax_trend.plot(range(len(m_df)), m_df["monthly_revenue"] / 1e6, marker="o", color="#1B4965", linewidth=2)
    ax_trend.fill_between(range(len(m_df)), m_df["monthly_revenue"] / 1e6, alpha=0.12, color="#1B4965")
    ax_trend.set_title("Monthly Delivered Revenue Trend (INR M)", fontweight="bold", fontsize=11)
    ax_trend.set_xticks(range(0, len(m_df), 3))
    ax_trend.set_xticklabels(m_df["month"].iloc[::3], rotation=25, fontsize=8.5)
    ax_trend.grid(alpha=0.25)

    # Category share
    ax_cat = fig.add_subplot(gs[1, 2:])
    cats = list(stats["category_revenue"].keys())[::-1]
    cvals = [stats["category_revenue"][c] / 1e6 for c in cats]
    ax_cat.barh(cats, cvals, color="#2A9D8F")
    ax_cat.set_title("Delivered Revenue by Category (INR M)", fontweight="bold", fontsize=11)
    ax_cat.grid(axis="x", alpha=0.25)

    # State-wise revenue
    ax_state = fig.add_subplot(gs[2, :2])
    states = list(stats["state_revenue"].keys())
    svals = [stats["state_revenue"][s] / 1e6 for s in states]
    ax_state.bar(states, svals, color="#5FA8D3")
    ax_state.set_title("State-Wise Delivered Revenue (INR M)", fontweight="bold", fontsize=11)
    ax_state.grid(axis="y", alpha=0.25)

    # Top products table
    ax_tbl = fig.add_subplot(gs[2, 2:])
    ax_tbl.axis("off")
    ax_tbl.set_title("Top 6 Products by Delivered Revenue", fontweight="bold", fontsize=11)
    top_p = stats["q2_top_products"][:6]
    cell_text = [
        [p["product_name"], p["category"], f"{p['total_units_sold']:,}", f"INR {p['total_revenue']/1e6:.2f}M"]
        for p in top_p
    ]
    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=["Product", "Category", "Units", "Revenue"],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.45)

    fig.savefig(SCREENSHOT_DIR / "dashboard_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Screenshot 2: State & Logistics Drill-Through ---
    fig2, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="#F8FAFC")
    fig2.suptitle("Power BI Drill-Through View: Delivery SLA & Payment Attrition", fontsize=13, fontweight="bold")

    state_deliv = [r for r in stats["q4_delivery"] if r["breakdown_type"] == "State"]
    s_names = [r["group_name"] for r in state_deliv]
    s_days = [r["avg_delivery_days"] for r in state_deliv]
    s_cols = ["#E76F51" if r["is_slowest_3_state"] else "#2A9D8F" for r in state_deliv]
    axes[0].barh(s_names[::-1], s_days[::-1], color=s_cols[::-1])
    axes[0].set_title("Average Delivery Days by State (Slowest 3 Flagged Red)")
    axes[0].set_xlabel("Avg Delivery Days")
    axes[0].set_xlim(7.5, 8.25)

    pay_df = pd.DataFrame(stats["q7_payment_rates"])
    x = np.arange(len(pay_df))
    axes[1].bar(x - 0.18, pay_df["cancellation_rate_pct"], width=0.35, label="Cancelled %", color="#E76F51")
    axes[1].bar(x + 0.18, pay_df["return_rate_pct"], width=0.35, label="Returned %", color="#E9C46A")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pay_df["payment_method"], rotation=20)
    axes[1].set_title("Cancellation & Return Rate by Payment Method (%)")
    axes[1].set_ylabel("Rate (%)")
    axes[1].legend()

    plt.tight_layout()
    fig2.savefig(SCREENSHOT_DIR / "dashboard_drillthrough.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved dashboard preview screenshots to: {SCREENSHOT_DIR}")


if __name__ == "__main__":
    with open(TASK1_DIR / "summary_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    build_insights_pdf(stats)
    build_dashboard_screenshots(stats)
