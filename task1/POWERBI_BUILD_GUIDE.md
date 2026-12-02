# Power BI Dashboard Build Guide (`dashboard.pbix`)

> **Note:** Power BI Desktop (`.pbix`) is a Windows GUI-only binary format and is not installed in this environment. All cleaned tables, DAX measures, custom theme JSON, and visual layout previews have been prepared so you can assemble and save `dashboard.pbix` in Power BI Desktop in under 10 minutes.

## 1. Load Data
1. Open **Power BI Desktop** -> **Get Data** -> **Text/CSV** (or connect directly to PostgreSQL via `task1/load_to_postgres.py`).
2. Load the four cleaned tables from `task1/cleaned_data/`:
   - `customers_clean.csv`
   - `products_clean.csv`
   - `orders_clean.csv`
   - `order_items_clean.csv`
3. Verify data types in Power Query:
   - `signup_date`, `order_date`, `delivery_date` -> `Date`
   - `price`, `unit_price`, `discount_pct`, `revenue` -> `Decimal Number`
   - `quantity`, `delivery_days` -> `Whole Number`

## 2. Create Star-Schema Relationships (Model View)
- `customers_clean[customer_id]` (1) -> `orders_clean[customer_id]` (*)
- `orders_clean[order_id]` (1) -> `order_items_clean[order_id]` (*)
- `products_clean[product_id]` (1) -> `order_items_clean[product_id]` (*)

## 3. Apply Theme & Create DAX Measures
1. Go to **View** -> **Themes** -> **Browse for themes** -> select `task1/powerbi_theme.json`.
2. Create a `_Measures` table (or add measures to `order_items_clean`) using the formulas in `task1/dax_measures.txt`:
   - `Total Revenue`
   - `Total Orders`
   - `Average Order Value`
   - `Repeat Customer %`
   - `Average Delivery Days`

## 4. Page 1: Executive Overview
- **Top Row (5 KPI Cards):**
  1. `Total Revenue` (Currency: `₹`)
  2. `Total Orders`
  3. `Average Order Value` (Currency: `₹`)
  4. `Repeat Customer %` (Percentage: `0.0%`)
  5. `Average Delivery Days` (`0.0 days`)
- **Left/Top Slicers (4):**
  - Date Range (`orders_clean[order_date]` Between slicer)
  - Category (`products_clean[category]` Dropdown)
  - State (`customers_clean[state]` Dropdown)
  - Payment Method (`orders_clean[payment_method]` Dropdown)
- **Main Visuals (4):**
  1. **Monthly Revenue Trend:** Line chart (`orders_clean[order_date]` Year-Month on X-axis, `Total Revenue` on Y-axis).
  2. **Revenue by Category:** Horizontal bar/donut chart (`products_clean[category]`, `Total Revenue`).
  3. **State-wise Revenue:** Bar chart or Filled Map (`customers_clean[state]`, `Total Revenue`, conditional formatting on `Average Delivery Days`).
  4. **Top Products Table:** Table visual (`product_name`, `category`, `Total Revenue`, `SUM(quantity)`), Top N filter = 10 by `Total Revenue`.

## 5. Page 2: State & Category Drill-Through / Tooltip Page
1. Create a second page named `State Drillthrough` (Page Information -> Allow use as **Drill-through** or **Tooltip**).
2. Drag `customers_clean[state]` into the **Drill-through fields** well.
3. Add visuals:
   - KPI cards for State Revenue, State Avg Delivery Days, State Cancel/Return Rate
   - Bar chart: `Average Delivery Days` by `products_clean[category]`
   - Stacked bar chart: `Total Orders` by `orders_clean[order_status]` and `payment_method`
4. Save as `task1/dashboard.pbix`.
