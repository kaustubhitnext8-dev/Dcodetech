-- ============================================================================
-- Task 1 (Medium): E-commerce Sales Analysis - SQL Queries (PostgreSQL)
-- Note: Uses cleaned tables: customers, products, orders, order_items
-- Revenue queries filter on order_status = 'Delivered' unless stated otherwise.
-- ============================================================================

-- 1. Monthly revenue and month-over-month growth % (using LAG)
WITH monthly_sales AS (
    SELECT
        DATE_TRUNC('month', o.order_date)::DATE AS sales_month,
        ROUND(SUM(oi.revenue)::NUMERIC, 2) AS monthly_revenue,
        COUNT(DISTINCT o.order_id) AS delivered_orders
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.order_status = 'Delivered'
    GROUP BY DATE_TRUNC('month', o.order_date)
)
SELECT
    TO_CHAR(sales_month, 'YYYY-MM') AS month,
    delivered_orders,
    monthly_revenue,
    LAG(monthly_revenue) OVER (ORDER BY sales_month) AS prev_month_revenue,
    ROUND(
        (
            (monthly_revenue - LAG(monthly_revenue) OVER (ORDER BY sales_month))
            / NULLIF(LAG(monthly_revenue) OVER (ORDER BY sales_month), 0)
        ) * 100,
        2
    ) AS mom_growth_pct
FROM monthly_sales
ORDER BY sales_month;


-- 2. Top 10 products by revenue, with their category and rank within the category
WITH product_revenue AS (
    SELECT
        p.product_id,
        p.product_name,
        p.category,
        ROUND(SUM(oi.revenue)::NUMERIC, 2) AS total_revenue,
        SUM(oi.quantity) AS total_units_sold
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.order_status = 'Delivered'
    GROUP BY p.product_id, p.product_name, p.category
),
ranked_products AS (
    SELECT
        product_id,
        product_name,
        category,
        total_units_sold,
        total_revenue,
        DENSE_RANK() OVER (
            PARTITION BY category
            ORDER BY total_revenue DESC
        ) AS rank_within_category
    FROM product_revenue
)
SELECT
    product_id,
    product_name,
    category,
    total_units_sold,
    total_revenue,
    rank_within_category
FROM ranked_products
ORDER BY total_revenue DESC
LIMIT 10;


-- 3. Percentage of customers who placed more than one order
WITH customer_order_counts AS (
    SELECT
        c.customer_id,
        COUNT(o.order_id) AS total_orders
    FROM customers c
    LEFT JOIN orders o ON c.customer_id = o.customer_id
    GROUP BY c.customer_id
)
SELECT
    COUNT(*) AS total_registered_customers,
    COUNT(*) FILTER (WHERE total_orders > 0) AS active_customers,
    COUNT(*) FILTER (WHERE total_orders > 1) AS repeat_customers,
    ROUND(
        COUNT(*) FILTER (WHERE total_orders > 1) * 100.0 / NULLIF(COUNT(*), 0),
        2
    ) AS repeat_pct_all_customers,
    ROUND(
        COUNT(*) FILTER (WHERE total_orders > 1) * 100.0 / NULLIF(COUNT(*) FILTER (WHERE total_orders > 0), 0),
        2
    ) AS repeat_pct_active_customers
FROM customer_order_counts;


-- 4. Average delivery days per category and per state; flag the slowest 3 states
-- Note: Uses Delivered orders (where delivery_days is observed for completed deliveries).
WITH order_delivery AS (
    SELECT
        o.order_id,
        c.state,
        p.category,
        o.delivery_days
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.order_status = 'Delivered'
      AND o.delivery_days IS NOT NULL
),
category_delivery AS (
    SELECT
        'Category'::TEXT AS breakdown_type,
        category AS group_name,
        ROUND(AVG(delivery_days)::NUMERIC, 2) AS avg_delivery_days,
        NULL::INT AS slowest_rank,
        FALSE AS is_slowest_3_state
    FROM (
        -- Deduplicate to order-category grain so multi-item orders in same category aren't double-weighted
        SELECT DISTINCT order_id, category, delivery_days
        FROM order_delivery
    ) dedup_cat
    GROUP BY category
),
state_delivery AS (
    SELECT
        'State'::TEXT AS breakdown_type,
        state AS group_name,
        ROUND(AVG(delivery_days)::NUMERIC, 2) AS avg_delivery_days,
        DENSE_RANK() OVER (ORDER BY AVG(delivery_days) DESC) AS slowest_rank
    FROM (
        -- Deduplicate to order grain for state-level delivery days
        SELECT DISTINCT order_id, state, delivery_days
        FROM order_delivery
    ) dedup_state
    GROUP BY state
)
SELECT
    breakdown_type,
    group_name,
    avg_delivery_days,
    slowest_rank,
    is_slowest_3_state
FROM category_delivery
UNION ALL
SELECT
    breakdown_type,
    group_name,
    avg_delivery_days,
    slowest_rank,
    (slowest_rank <= 3) AS is_slowest_3_state
FROM state_delivery
ORDER BY breakdown_type, avg_delivery_days DESC;


-- 5. Running total of spend per customer ordered by order date (window function)
WITH customer_order_spend AS (
    SELECT
        o.customer_id,
        o.order_id,
        o.order_date,
        ROUND(SUM(oi.revenue)::NUMERIC, 2) AS order_spend
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.order_status = 'Delivered'
    GROUP BY o.customer_id, o.order_id, o.order_date
)
SELECT
    customer_id,
    order_id,
    order_date,
    order_spend,
    SUM(order_spend) OVER (
        PARTITION BY customer_id
        ORDER BY order_date ASC, order_id ASC
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_spend
FROM customer_order_spend
ORDER BY customer_id, order_date, order_id;


-- 6. Customers in the top 10% by lifetime spend (using NTILE and PERCENT_RANK)
WITH customer_ltv AS (
    SELECT
        c.customer_id,
        c.customer_name,
        c.city,
        c.state,
        COUNT(DISTINCT o.order_id) AS delivered_orders,
        ROUND(SUM(oi.revenue)::NUMERIC, 2) AS lifetime_spend
    FROM customers c
    JOIN orders o ON c.customer_id = o.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.order_status = 'Delivered'
    GROUP BY c.customer_id, c.customer_name, c.city, c.state
),
ranked_customers AS (
    SELECT
        *,
        NTILE(10) OVER (ORDER BY lifetime_spend DESC) AS spend_decile,
        ROUND((PERCENT_RANK() OVER (ORDER BY lifetime_spend DESC) * 100)::NUMERIC, 2) AS top_percentile_rank
    FROM customer_ltv
)
SELECT
    customer_id,
    customer_name,
    city,
    state,
    delivered_orders,
    lifetime_spend,
    spend_decile,
    top_percentile_rank
FROM ranked_customers
WHERE spend_decile = 1
ORDER BY lifetime_spend DESC;


-- 7. Cancellation and return rate by payment method
SELECT
    payment_method,
    COUNT(*) AS total_orders,
    COUNT(*) FILTER (WHERE order_status = 'Delivered') AS delivered_orders,
    COUNT(*) FILTER (WHERE order_status = 'Cancelled') AS cancelled_orders,
    COUNT(*) FILTER (WHERE order_status = 'Returned') AS returned_orders,
    COUNT(*) FILTER (WHERE order_status = 'Shipped') AS shipped_orders,
    ROUND(
        COUNT(*) FILTER (WHERE order_status = 'Cancelled') * 100.0 / NULLIF(COUNT(*), 0),
        2
    ) AS cancellation_rate_pct,
    ROUND(
        COUNT(*) FILTER (WHERE order_status = 'Returned') * 100.0 / NULLIF(COUNT(*), 0),
        2
    ) AS return_rate_pct,
    ROUND(
        COUNT(*) FILTER (WHERE order_status IN ('Cancelled', 'Returned')) * 100.0 / NULLIF(COUNT(*), 0),
        2
    ) AS combined_cancel_return_rate_pct
FROM orders
GROUP BY payment_method
ORDER BY combined_cancel_return_rate_pct DESC;
