"""Verify all 7 Task 1 SQL queries against cleaned CSVs using SQLite and save exact metrics."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

TASK1_DIR = Path(__file__).resolve().parent
CLEAN_DIR = TASK1_DIR / "cleaned_data"


def main() -> None:
    customers = pd.read_csv(CLEAN_DIR / "customers_clean.csv")
    products = pd.read_csv(CLEAN_DIR / "products_clean.csv")
    orders = pd.read_csv(CLEAN_DIR / "orders_clean.csv")
    order_items = pd.read_csv(CLEAN_DIR / "order_items_clean.csv")

    conn = sqlite3.connect(":memory:")
    customers.to_sql("customers", conn, index=False)
    products.to_sql("products", conn, index=False)
    orders.to_sql("orders", conn, index=False)
    order_items.to_sql("order_items", conn, index=False)

    q1 = pd.read_sql_query(
        """
        WITH monthly_sales AS (
            SELECT
                substr(o.order_date, 1, 7) AS month,
                ROUND(SUM(oi.revenue), 2) AS monthly_revenue,
                COUNT(DISTINCT o.order_id) AS delivered_orders
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.order_status = 'Delivered'
            GROUP BY substr(o.order_date, 1, 7)
        )
        SELECT
            month,
            delivered_orders,
            monthly_revenue,
            LAG(monthly_revenue) OVER (ORDER BY month) AS prev_month_revenue,
            ROUND(
                ((monthly_revenue - LAG(monthly_revenue) OVER (ORDER BY month))
                / NULLIF(LAG(monthly_revenue) OVER (ORDER BY month), 0)) * 100.0,
                2
            ) AS mom_growth_pct
        FROM monthly_sales
        ORDER BY month
        """,
        conn,
    )

    q2 = pd.read_sql_query(
        """
        WITH product_revenue AS (
            SELECT
                p.product_id,
                p.product_name,
                p.category,
                ROUND(SUM(oi.revenue), 2) AS total_revenue,
                SUM(oi.quantity) AS total_units_sold
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.order_status = 'Delivered'
            GROUP BY p.product_id, p.product_name, p.category
        ),
        ranked_products AS (
            SELECT
                *,
                DENSE_RANK() OVER (PARTITION BY category ORDER BY total_revenue DESC) AS rank_within_category
            FROM product_revenue
        )
        SELECT product_id, product_name, category, total_units_sold, total_revenue, rank_within_category
        FROM ranked_products
        ORDER BY total_revenue DESC
        LIMIT 10
        """,
        conn,
    )

    q3 = pd.read_sql_query(
        """
        WITH customer_order_counts AS (
            SELECT c.customer_id, COUNT(o.order_id) AS total_orders
            FROM customers c
            LEFT JOIN orders o ON c.customer_id = o.customer_id
            GROUP BY c.customer_id
        )
        SELECT
            COUNT(*) AS total_registered_customers,
            SUM(CASE WHEN total_orders > 0 THEN 1 ELSE 0 END) AS active_customers,
            SUM(CASE WHEN total_orders > 1 THEN 1 ELSE 0 END) AS repeat_customers,
            ROUND(SUM(CASE WHEN total_orders > 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS repeat_pct_all_customers,
            ROUND(SUM(CASE WHEN total_orders > 1 THEN 1 ELSE 0 END) * 100.0 / SUM(CASE WHEN total_orders > 0 THEN 1 ELSE 0 END), 2) AS repeat_pct_active_customers
        FROM customer_order_counts
        """,
        conn,
    )

    q4 = pd.read_sql_query(
        """
        WITH order_delivery AS (
            SELECT o.order_id, c.state, p.category, o.delivery_days
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.order_status = 'Delivered' AND o.delivery_days IS NOT NULL
        ),
        category_delivery AS (
            SELECT
                'Category' AS breakdown_type,
                category AS group_name,
                ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
                NULL AS slowest_rank,
                0 AS is_slowest_3_state
            FROM (SELECT DISTINCT order_id, category, delivery_days FROM order_delivery)
            GROUP BY category
        ),
        state_delivery AS (
            SELECT
                'State' AS breakdown_type,
                state AS group_name,
                ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
                DENSE_RANK() OVER (ORDER BY AVG(delivery_days) DESC) AS slowest_rank
            FROM (SELECT DISTINCT order_id, state, delivery_days FROM order_delivery)
            GROUP BY state
        )
        SELECT breakdown_type, group_name, avg_delivery_days, slowest_rank, is_slowest_3_state FROM category_delivery
        UNION ALL
        SELECT breakdown_type, group_name, avg_delivery_days, slowest_rank, CASE WHEN slowest_rank <= 3 THEN 1 ELSE 0 END AS is_slowest_3_state FROM state_delivery
        ORDER BY breakdown_type, avg_delivery_days DESC
        """,
        conn,
    )

    q5 = pd.read_sql_query(
        """
        WITH customer_order_spend AS (
            SELECT o.customer_id, o.order_id, o.order_date, ROUND(SUM(oi.revenue), 2) AS order_spend
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.order_status = 'Delivered'
            GROUP BY o.customer_id, o.order_id, o.order_date
        )
        SELECT
            customer_id, order_id, order_date, order_spend,
            ROUND(SUM(order_spend) OVER (PARTITION BY customer_id ORDER BY order_date, order_id), 2) AS running_total_spend
        FROM customer_order_spend
        ORDER BY customer_id, order_date, order_id
        LIMIT 12
        """,
        conn,
    )

    q6 = pd.read_sql_query(
        """
        WITH customer_ltv AS (
            SELECT
                c.customer_id, c.customer_name, c.city, c.state,
                COUNT(DISTINCT o.order_id) AS delivered_orders,
                ROUND(SUM(oi.revenue), 2) AS lifetime_spend
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.order_status = 'Delivered'
            GROUP BY c.customer_id, c.customer_name, c.city, c.state
        ),
        ranked_customers AS (
            SELECT *, NTILE(10) OVER (ORDER BY lifetime_spend DESC) AS spend_decile
            FROM customer_ltv
        )
        SELECT * FROM ranked_customers WHERE spend_decile = 1 ORDER BY lifetime_spend DESC
        """,
        conn,
    )

    q7 = pd.read_sql_query(
        """
        SELECT
            payment_method,
            COUNT(*) AS total_orders,
            SUM(CASE WHEN order_status = 'Delivered' THEN 1 ELSE 0 END) AS delivered_orders,
            SUM(CASE WHEN order_status = 'Cancelled' THEN 1 ELSE 0 END) AS cancelled_orders,
            SUM(CASE WHEN order_status = 'Returned' THEN 1 ELSE 0 END) AS returned_orders,
            ROUND(SUM(CASE WHEN order_status = 'Cancelled' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS cancellation_rate_pct,
            ROUND(SUM(CASE WHEN order_status = 'Returned' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS return_rate_pct,
            ROUND(SUM(CASE WHEN order_status IN ('Cancelled', 'Returned') THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS combined_cancel_return_rate_pct
        FROM orders
        GROUP BY payment_method
        ORDER BY combined_cancel_return_rate_pct DESC
        """,
        conn,
    )

    delivered = orders[orders["order_status"] == "Delivered"]
    delivered_items = order_items.merge(delivered[["order_id"]], on="order_id", how="inner")
    total_revenue = float(delivered_items["revenue"].sum())
    delivered_count = int(len(delivered))
    aov = total_revenue / delivered_count
    avg_delivery_days = float(delivered["delivery_days"].mean())

    cat_share = (
        delivered_items.merge(products[["product_id", "category"]], on="product_id")
        .groupby("category")["revenue"]
        .sum()
        .sort_values(ascending=False)
    )
    state_rev = (
        delivered_items.merge(delivered[["order_id", "customer_id"]], on="order_id")
        .merge(customers[["customer_id", "state"]], on="customer_id")
        .groupby("state")["revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    summary = {
        "total_revenue": round(total_revenue, 2),
        "total_orders": int(len(orders)),
        "delivered_orders": delivered_count,
        "average_order_value": round(aov, 2),
        "repeat_customer_pct_all": float(q3.loc[0, "repeat_pct_all_customers"]),
        "repeat_customer_pct_active": float(q3.loc[0, "repeat_pct_active_customers"]),
        "avg_delivery_days": round(avg_delivery_days, 2),
        "top_10_pct_customer_count": int(len(q6)),
        "top_10_pct_revenue_share": round(float(q6["lifetime_spend"].sum()) / total_revenue * 100.0, 2),
        "category_revenue": {k: round(float(v), 2) for k, v in cat_share.items()},
        "state_revenue": {k: round(float(v), 2) for k, v in state_rev.items()},
        "q1_months": q1.to_dict(orient="records"),
        "q2_top_products": q2.to_dict(orient="records"),
        "q3_repeat": q3.to_dict(orient="records")[0],
        "q4_delivery": q4.to_dict(orient="records"),
        "q7_payment_rates": q7.to_dict(orient="records"),
    }

    with open(TASK1_DIR / "summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== SQL QUERY VERIFICATION SUMMARY ===")
    print("Q1 Monthly rows:", len(q1), "| Peak month:", q1.loc[q1["monthly_revenue"].idxmax()].to_dict())
    print("Q2 Top 3 products:\n", q2.head(3).to_string(index=False))
    print("Q3 Repeat customers:\n", q3.to_string(index=False))
    print("Q4 Delivery breakdown:\n", q4.to_string(index=False))
    print("Q5 Sample running totals:\n", q5.head(5).to_string(index=False))
    print(f"Q6 Top 10% customers: {len(q6)} customers contributing {summary['top_10_pct_revenue_share']:.2f}% of revenue")
    print("Q7 Payment cancel/return rates:\n", q7.to_string(index=False))


if __name__ == "__main__":
    main()
