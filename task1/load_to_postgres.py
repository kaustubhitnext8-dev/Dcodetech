"""Load cleaned Task 1 e-commerce tables into PostgreSQL.

Usage:
    Set environment variables (or pass defaults):
        PGHOST=localhost
        PGPORT=5432
        PGDATABASE=ecommerce_db
        PGUSER=postgres
        PGPASSWORD=<your_password>

    python task1/load_to_postgres.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


CLEANED_DIR = Path(__file__).resolve().parent / "cleaned_data"

DDL_STATEMENTS = """
DROP TABLE IF EXISTS order_items CASCADE;
DROP TABLE IF EXISTS orders CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS customers CASCADE;

CREATE TABLE customers (
    customer_id   VARCHAR(16) PRIMARY KEY,
    customer_name VARCHAR(120) NOT NULL,
    city          VARCHAR(80) NOT NULL,
    state         VARCHAR(8) NOT NULL,
    signup_date   DATE NOT NULL
);

CREATE TABLE products (
    product_id   VARCHAR(16) PRIMARY KEY,
    product_name VARCHAR(160) NOT NULL,
    category     VARCHAR(80) NOT NULL,
    price        NUMERIC(12, 2) NOT NULL
);

CREATE TABLE orders (
    order_id       VARCHAR(16) PRIMARY KEY,
    customer_id    VARCHAR(16) NOT NULL REFERENCES customers(customer_id),
    order_date     DATE NOT NULL,
    delivery_date  DATE,
    order_status   VARCHAR(32) NOT NULL,
    payment_method VARCHAR(32) NOT NULL,
    delivery_days  INTEGER
);

CREATE TABLE order_items (
    order_item_id VARCHAR(16) PRIMARY KEY,
    order_id      VARCHAR(16) NOT NULL REFERENCES orders(order_id),
    product_id    VARCHAR(16) NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    NUMERIC(12, 2) NOT NULL,
    discount_pct  NUMERIC(5, 2) NOT NULL,
    revenue       NUMERIC(14, 2) NOT NULL
);
"""


def get_database_url() -> str:
    """Build PostgreSQL connection URL from environment variables."""
    if url := os.getenv("DATABASE_URL"):
        return url
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5432")
    db = os.getenv("PGDATABASE", "ecommerce_db")
    user = os.getenv("PGUSER", "postgres")
    password = os.getenv("PGPASSWORD", "")
    if password:
        return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
    return f"postgresql+psycopg2://{user}@{host}:{port}/{db}"


def load_tables() -> None:
    """Create schema and bulk-load cleaned CSVs into PostgreSQL."""
    engine = create_engine(get_database_url())

    customers = pd.read_csv(CLEANED_DIR / "customers_clean.csv", parse_dates=["signup_date"])
    products = pd.read_csv(CLEANED_DIR / "products_clean.csv")
    orders = pd.read_csv(
        CLEANED_DIR / "orders_clean.csv",
        parse_dates=["order_date", "delivery_date"],
    )
    order_items = pd.read_csv(CLEANED_DIR / "order_items_clean.csv")

    with engine.begin() as conn:
        for stmt in DDL_STATEMENTS.strip().split(";"):
            if stmt.strip():
                conn.execute(text(stmt))

    customers.to_sql("customers", engine, if_exists="append", index=False, method="multi", chunksize=1000)
    products.to_sql("products", engine, if_exists="append", index=False, method="multi", chunksize=1000)
    orders.to_sql("orders", engine, if_exists="append", index=False, method="multi", chunksize=1000)
    order_items.to_sql("order_items", engine, if_exists="append", index=False, method="multi", chunksize=1000)

    print("Successfully loaded cleaned tables into PostgreSQL:")
    print(f"  customers:   {len(customers):,} rows")
    print(f"  products:    {len(products):,} rows")
    print(f"  orders:      {len(orders):,} rows")
    print(f"  order_items: {len(order_items):,} rows")


if __name__ == "__main__":
    load_tables()
