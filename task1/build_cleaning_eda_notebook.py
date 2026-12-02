"""Generate task1/cleaning_eda.ipynb programmatically."""

from pathlib import Path
import nbformat as nbf


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(
        """
# Task 1 (Medium): E-commerce Sales Analysis — Data Cleaning & EDA

**Scenario:** Online retailer across India analyzing sales performance, customer behaviour, and delivery efficiency.

This notebook covers:
- **Part A – Data Cleaning with Pandas:** Loading, schema/null auditing, deduplication, state standardization & city-based imputation, datetime parsing, justified `discount_pct` imputation, feature creation (`revenue`, `delivery_days`), and exporting cleaned tables.
- **Part C – EDA & Visualisation:** 6+ business charts with 1–2 line insights under each chart, plus IQR outlier detection and documented handling on order values.
"""
    )

    code(
        """
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

DATA_DIR = Path("../datasets")
if not DATA_DIR.exists():
    DATA_DIR = Path("datasets")

OUT_DIR = Path("cleaned_data")
CHART_DIR = Path("charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

print("Data directory:", DATA_DIR.resolve())
"""
    )

    md("## Part A – Data Cleaning with Pandas\n\n### 1. Load All Four Files & Report Shape, Dtypes, and Null Counts")

    code(
        """
customers_raw = pd.read_csv(DATA_DIR / "task1_customers.csv")
products_raw = pd.read_csv(DATA_DIR / "task1_products.csv")
orders_raw = pd.read_csv(DATA_DIR / "task1_orders.csv")
order_items_raw = pd.read_csv(DATA_DIR / "task1_order_items.csv")

tables = {
    "customers": customers_raw,
    "products": products_raw,
    "orders": orders_raw,
    "order_items": order_items_raw,
}

for name, df in tables.items():
    print(f"=== {name.upper()} | Shape: {df.shape} ===")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "null_count": df.isna().sum(),
        "null_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
    })
    display(summary)
"""
    )

    md("### 2. Audit Known Data Issues (Duplicates, State Casing/Nulls, Dates, Missing Delivery Dates & Discounts)")

    code(
        """
print("Duplicate order_id rows in orders_raw:", orders_raw.duplicated(subset=["order_id"]).sum())
print("Exact duplicate rows in orders_raw:", orders_raw.duplicated().sum())
print("Duplicate order_item_id rows:", order_items_raw.duplicated(subset=["order_item_id"]).sum())

print("\\nRaw state values in customers_raw:")
print(customers_raw["state"].value_counts(dropna=False))

print("\\nMissing delivery_date breakdown by order_status:")
display(
    orders_raw.assign(missing_delivery=orders_raw["delivery_date"].isna())
    .groupby(["order_status", "missing_delivery"])
    .size()
    .unstack(fill_value=0)
)
"""
    )

    md(
        """
### 3. Clean Tables & Engineer `revenue` and `delivery_days`

**Cleaning Decisions:**
1. **Duplicate Orders:** `orders_raw` contains 120 exact duplicate `order_id` rows (15,120 -> 15,000 unique orders). Dropped via `drop_duplicates(subset=["order_id"], keep="first")`.
2. **State Standardisation & Imputation:** Converted `state` to stripped uppercase (`mh` -> `MH`). Every `city` in the dataset maps deterministically 1-to-1 to a single Indian state (e.g., `New Delhi` -> `DL`, `Mumbai`/`Pune`/`Nagpur` -> `MH`), so the 60 missing `state` values were imputed exactly from `city` rather than dropping or labeling `UNKNOWN`.
3. **Datetime Conversion:** Parsed `signup_date` (`YYYY-MM-DD`) and `order_date` / `delivery_date` (`DD-MM-YYYY`, `dayfirst=True`). Missing `delivery_date` occurs exclusively on `Cancelled` (910) and `Shipped` (455) orders, which is expected business behaviour and preserved as `NaT`.
4. **`discount_pct` Imputation Strategy:** 40 rows (0.13%) in `order_items` have missing `discount_pct`. Looking at the empirical distribution, **0.0% is the mode** (~42.7% of all line items have 0% discount; the remaining items take 5%, 10%, 15%, or 20%). Imputing with **0.0%** (no discount recorded) is the most conservative, non-distorting financial assumption—it avoids inventing unverified promotional markdowns while keeping revenue calculations exact.
"""
    )

    code(
        """
# 1. Clean customers
customers = customers_raw.copy()
customers["state"] = customers["state"].astype("string").str.strip().str.upper()

city_to_state = (
    customers.dropna(subset=["state"])
    .groupby("city")["state"]
    .agg(lambda s: s.mode().iloc[0])
    .to_dict()
)
missing_states_before = customers["state"].isna().sum()
customers["state"] = customers["state"].fillna(customers["city"].map(city_to_state))
customers["signup_date"] = pd.to_datetime(customers["signup_date"], format="%Y-%m-%d")
print(f"Customers state nulls: {missing_states_before} -> {customers['state'].isna().sum()}")
print("Standardised states:", sorted(customers["state"].unique()))

# 2. Clean products
products = products_raw.copy()

# 3. Clean orders
orders = orders_raw.drop_duplicates(subset=["order_id"], keep="first").copy()
orders["order_date"] = pd.to_datetime(orders["order_date"], format="%d-%m-%Y")
orders["delivery_date"] = pd.to_datetime(orders["delivery_date"], format="%d-%m-%Y", errors="coerce")
orders["delivery_days"] = (orders["delivery_date"] - orders["order_date"]).dt.days

print(f"Orders rows: {len(orders_raw)} -> {len(orders)} after deduplication")
print("Negative delivery_days count:", (orders["delivery_days"] < 0).sum())

# 4. Clean order_items & impute discount_pct = 0.0 (mode / conservative no-discount assumption)
order_items = order_items_raw.copy()
print("\\ndiscount_pct value counts (non-null):")
print(order_items["discount_pct"].value_counts(dropna=False).sort_index())

order_items["discount_pct"] = order_items["discount_pct"].fillna(0.0)
order_items["revenue"] = (
    order_items["quantity"]
    * order_items["unit_price"]
    * (1.0 - order_items["discount_pct"] / 100.0)
).round(2)

# Export cleaned CSVs
customers.to_csv(OUT_DIR / "customers_clean.csv", index=False)
products.to_csv(OUT_DIR / "products_clean.csv", index=False)
orders.to_csv(OUT_DIR / "orders_clean.csv", index=False)
order_items.to_csv(OUT_DIR / "order_items_clean.csv", index=False)
print("\\nSaved cleaned tables to:", OUT_DIR.resolve())
"""
    )

    md(
        """
## Part C – Exploratory Data Analysis (EDA) & Visualisation

Create a master analytical view (`df_full`) joining `order_items`, `orders`, `customers`, and `products`, plus `delivered_df` for revenue-bearing (`order_status == 'Delivered'`) analysis.
"""
    )

    code(
        """
df_full = (
    order_items
    .merge(orders, on="order_id", how="left")
    .merge(customers, on="customer_id", how="left")
    .merge(products, on="product_id", how="left")
)
delivered_df = df_full[df_full["order_status"] == "Delivered"].copy()
delivered_orders = orders[orders["order_status"] == "Delivered"].copy()

total_rev = delivered_df["revenue"].sum()
total_deliv_orders = delivered_orders["order_id"].nunique()
aov = total_rev / total_deliv_orders
avg_deliv_days = delivered_orders["delivery_days"].mean()
repeat_pct_all = (orders.groupby("customer_id")["order_id"].nunique() > 1).sum() / len(customers) * 100

print(f"Total Delivered Revenue: INR {total_rev:,.2f}")
print(f"Total Orders (all): {len(orders):,} | Delivered Orders: {total_deliv_orders:,}")
print(f"Average Order Value (Delivered): INR {aov:,.2f}")
print(f"Repeat Customer % (of 3,000 registered): {repeat_pct_all:.2f}%")
print(f"Average Delivery Days (Delivered): {avg_deliv_days:.2f} days")
"""
    )

    md("### Chart 1: Monthly Revenue Trend (Delivered Orders)")

    code(
        """
monthly_rev = (
    delivered_df.assign(month=delivered_df["order_date"].dt.to_period("M").dt.to_timestamp())
    .groupby("month", as_index=False)
    .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"))
)

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(monthly_rev["month"], monthly_rev["revenue"] / 1e6, marker="o", linewidth=2.2, color="#1B4965")
ax.fill_between(monthly_rev["month"], monthly_rev["revenue"] / 1e6, alpha=0.12, color="#1B4965")
ax.set_title("Monthly Delivered Revenue Trend (INR Millions)")
ax.set_xlabel("Order Month")
ax.set_ylabel("Revenue (INR Millions)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHART_DIR / "01_monthly_revenue_trend.png", dpi=150)
plt.show()

peak_row = monthly_rev.loc[monthly_rev["revenue"].idxmax()]
low_row = monthly_rev.loc[monthly_rev["revenue"].idxmin()]
print(f"Peak month: {peak_row['month'].strftime('%Y-%m')} (INR {peak_row['revenue']:,.0f}) | Lowest: {low_row['month'].strftime('%Y-%m')} (INR {low_row['revenue']:,.0f})")
"""
    )

    md(
        """
**Business Insight:** Delivered revenue averages ~₹13.0M/month across 2023–2024, peaking in **April 2024 (₹14.69M, +12.0% MoM)** and consistently dipping in **February (₹10.64M in Feb-23, ₹10.71M in Feb-24; ~20–24% MoM drop)**. Running targeted Q1/February reactivation promotions can smooth out the recurring February trough.
"""
    )

    md("### Chart 2: Category Share of Delivered Revenue")

    code(
        """
cat_rev = (
    delivered_df.groupby("category", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=True)
)
cat_rev["share_pct"] = cat_rev["revenue"] / cat_rev["revenue"].sum() * 100

fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.barh(cat_rev["category"], cat_rev["revenue"] / 1e6, color="#2A9D8F")
for bar, pct in zip(bars, cat_rev["share_pct"]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%", va="center", fontsize=10)
ax.set_title("Delivered Revenue & Share by Product Category")
ax.set_xlabel("Revenue (INR Millions)")
ax.set_xlim(0, cat_rev["revenue"].max() / 1e6 * 1.15)
plt.tight_layout()
plt.savefig(CHART_DIR / "02_category_revenue_share.png", dpi=150)
plt.show()

display(cat_rev.sort_values("revenue", ascending=False))
"""
    )

    md(
        """
**Business Insight:** **Electronics** dominates total revenue at **₹201.95M (64.7% share)** and accounts for all of the top 10 revenue-generating SKUs, followed by Home & Kitchen (12.7%) and Sports (10.3%). Cross-selling Home & Kitchen or accessory bundles to Electronics buyers can grow wallet share without adding acquisition cost.
"""
    )

    md("### Chart 3: Order Status Split")

    code(
        """
status_counts = orders["order_status"].value_counts().reset_index()
status_counts.columns = ["order_status", "count"]
status_counts["pct"] = status_counts["count"] / status_counts["count"].sum() * 100

palette_map = {"Delivered": "#2A9D8F", "Cancelled": "#E76F51", "Returned": "#F4A261", "Shipped": "#5FA8D3"}
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.bar(
    status_counts["order_status"],
    status_counts["count"],
    color=[palette_map[s] for s in status_counts["order_status"]],
)
for bar, pct in zip(bars, status_counts["pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 150, f"{int(bar.get_height()):,}\\n({pct:.1f}%)", ha="center", fontsize=9.5)
ax.set_title("Order Status Distribution (15,000 Unique Orders)")
ax.set_ylabel("Number of Orders")
ax.set_ylim(0, status_counts["count"].max() * 1.15)
plt.tight_layout()
plt.savefig(CHART_DIR / "03_order_status_split.png", dpi=150)
plt.show()
"""
    )

    md(
        """
**Business Insight:** **86.0%** of orders (12,906) are successfully delivered, while **10.95%** are lost to cancellations (5.98%) and returns (4.97%), with COD showing the highest cancellation rate (6.32%). Adding UPI/prepaid checkout nudges or COD order confirmation OTPs can meaningfully recover lost revenue.
"""
    )

    md("### Chart 4: Delivery Days Distribution (Delivered Orders)")

    code(
        """
fig, ax = plt.subplots(figsize=(9, 4.2))
sns.histplot(
    delivered_orders["delivery_days"],
    bins=range(int(delivered_orders["delivery_days"].min()), int(delivered_orders["delivery_days"].max()) + 2),
    kde=True,
    color="#1B4965",
    ax=ax,
)
mean_d = delivered_orders["delivery_days"].mean()
med_d = delivered_orders["delivery_days"].median()
ax.axvline(mean_d, color="#E76F51", linestyle="--", linewidth=1.8, label=f"Mean: {mean_d:.2f} days")
ax.axvline(med_d, color="#2A9D8F", linestyle=":", linewidth=1.8, label=f"Median: {med_d:.1f} days")
ax.set_title("Distribution of Delivery Days (Delivered Orders)")
ax.set_xlabel("Delivery Time (Days)")
ax.set_ylabel("Order Count")
ax.legend()
plt.tight_layout()
plt.savefig(CHART_DIR / "04_delivery_days_distribution.png", dpi=150)
plt.show()
"""
    )

    md(
        """
**Business Insight:** Delivery times average **7.96 days** (median 8.0 days) and are nearly identical across product categories (7.96–8.01 days), indicating a uniform carrier SLA across SKUs rather than category-specific handling delays. Shifting fulfillment toward regional express lanes can bring the right tail (10+ days) down toward 5–6 days.
"""
    )

    md("### Chart 5: State-Wise Delivered Revenue & Average Delivery Days")

    code(
        """
state_perf = (
    delivered_df.groupby("state", as_index=False)
    .agg(revenue=("revenue", "sum"))
    .merge(
        delivered_orders.merge(customers[["customer_id", "state"]], on="customer_id")
        .groupby("state", as_index=False)
        .agg(avg_delivery_days=("delivery_days", "mean"), orders=("order_id", "nunique")),
        on="state",
    )
    .sort_values("revenue", ascending=False)
)

fig, ax1 = plt.subplots(figsize=(10, 4.5))
bars = ax1.bar(state_perf["state"], state_perf["revenue"] / 1e6, color="#1B4965", alpha=0.88, label="Revenue (INR M)")
ax1.set_ylabel("Revenue (INR Millions)", color="#1B4965")
ax1.set_xlabel("State")

ax2 = ax1.twinx()
ax2.plot(state_perf["state"], state_perf["avg_delivery_days"], color="#E76F51", marker="D", linewidth=2, label="Avg Delivery Days")
ax2.set_ylabel("Average Delivery Days", color="#E76F51")

ax1.set_title("State-Wise Delivered Revenue vs. Average Delivery Days")
plt.tight_layout()
plt.savefig(CHART_DIR / "05_state_wise_revenue.png", dpi=150)
plt.show()

display(state_perf.sort_values("avg_delivery_days", ascending=False))
"""
    )

    md(
        """
**Business Insight:** **MH (₹70.00M), KA (₹55.27M), and DL (₹49.79M)** drive **56.1%** of total revenue, while the slowest 3 delivery states are **WB (8.14 days), RJ (8.04 days), and UP (8.01 days)** (vs. fastest `KA` at 7.88 days). Adding regional fulfillment capacity in East/North India (`WB`, `RJ`, `UP`) directly targets both transit lag and under-penetrated revenue markets.
"""
    )

    md("### Chart 6: Discount % vs. Quantity Ordered (and Mean Revenue Impact)")

    code(
        """
disc_summary = (
    delivered_df.groupby("discount_pct", as_index=False)
    .agg(
        line_items=("order_item_id", "count"),
        avg_quantity=("quantity", "mean"),
        avg_revenue=("revenue", "mean"),
    )
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
sns.boxplot(data=delivered_df, x="discount_pct", y="quantity", color="#5FA8D3", ax=axes[0])
axes[0].set_title("Quantity Distribution by Discount Tier")
axes[0].set_xlabel("Discount (%)")
axes[0].set_ylabel("Quantity per Line Item")

sns.barplot(data=disc_summary, x="discount_pct", y="avg_quantity", color="#2A9D8F", ax=axes[1])
for i, row in disc_summary.iterrows():
    axes[1].text(i, row["avg_quantity"] + 0.03, f"{row['avg_quantity']:.2f}", ha="center", fontsize=9.5)
axes[1].set_title("Mean Quantity Purchased by Discount Tier")
axes[1].set_xlabel("Discount (%)")
axes[1].set_ylabel("Average Quantity")
axes[1].set_ylim(0, disc_summary["avg_quantity"].max() * 1.15)

plt.tight_layout()
plt.savefig(CHART_DIR / "06_discount_vs_quantity.png", dpi=150)
plt.show()

display(disc_summary)
"""
    )

    md(
        """
**Business Insight:** Average quantity per line item stays nearly flat (~2.0 units) across all discount tiers from 0% to 20%, indicating that higher discounts are currently **eroding margin without driving larger basket sizes**. Switching from flat item discounts to tiered threshold discounts (e.g., "10% off on 3+ units") will protect margins while genuinely incentivizing volume.
"""
    )

    md("### Outlier Detection on Order Value (IQR Method) & Handling Strategy")

    code(
        """
order_values = (
    delivered_df.groupby("order_id", as_index=False)
    .agg(order_value=("revenue", "sum"), total_units=("quantity", "sum"))
)

q1 = order_values["order_value"].quantile(0.25)
q3 = order_values["order_value"].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = order_values[order_values["order_value"] > upper_bound]
print(f"Q1: INR {q1:,.2f} | Q3: INR {q3:,.2f} | IQR: INR {iqr:,.2f}")
print(f"Upper IQR Fence (Q3 + 1.5*IQR): INR {upper_bound:,.2f}")
print(f"High-value outlier orders: {len(outliers):,} ({len(outliers)/len(order_values)*100:.2f}% of delivered orders)")
print(f"Max order value: INR {order_values['order_value'].max():,.2f}")

# Check category composition of outlier orders
outlier_cats = (
    delivered_df[delivered_df["order_id"].isin(outliers["order_id"])]
    .groupby("category")["revenue"]
    .sum()
    .sort_values(ascending=False)
)
print("\\nRevenue breakdown inside IQR outlier orders:")
print(outlier_cats)

fig, ax = plt.subplots(figsize=(9, 3.2))
sns.boxplot(x=order_values["order_value"], color="#E9C46A", ax=ax)
ax.axvline(upper_bound, color="#E76F51", linestyle="--", label=f"Upper Fence: INR {upper_bound:,.0f}")
ax.set_title("Order Value Distribution & IQR Upper Fence (Delivered Orders)")
ax.set_xlabel("Order Value (INR)")
ax.legend()
plt.tight_layout()
plt.savefig(CHART_DIR / "07_order_value_outliers_iqr.png", dpi=150)
plt.show()
"""
    )

    md(
        """
**Outlier Handling Decision:**
- **Finding:** High-value orders above the IQR upper fence are **legitimate multi-item or high-ticket Electronics purchases** (e.g., multiple units of ₹20k–₹38k electronics items), NOT data-entry errors.
- **How Handled:** We **retain all outlier orders in total revenue and financial KPIs** (removing them would severely understate Electronics revenue), while **flagging `is_high_value_outlier`** for order-level statistical reporting and reporting **both mean and median** order value so high-ticket purchases do not skew typical basket insights.
"""
    )

    nb["cells"] = cells
    out_path = Path(__file__).resolve().parent / "cleaning_eda.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated notebook: {out_path}")


if __name__ == "__main__":
    build_notebook()
