"""
02_clean_features.py
Data quality checks, cleaning, and RFM + behavioural feature engineering.

Run:
    python 02_clean_features.py
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
tx = pd.read_csv(DATA_DIR / "transactions.csv", parse_dates=["date"])
customers = pd.read_csv(DATA_DIR / "customers.csv", parse_dates=["signup_date"])

# ---------------------------------------------------------------------------
# Data quality checks (mimics what Great Expectations would assert)
# ---------------------------------------------------------------------------
assert tx["units_sold"].min() >= 0, "Negative units_sold found"
assert tx["revenue"].min() >= 0, "Negative revenue found"
assert tx["date"].isna().sum() == 0, "Null dates found"
dupe_count = tx.duplicated(subset=["transaction_id"]).sum()
assert dupe_count == 0, f"{dupe_count} duplicate transaction_ids"

null_report = tx.isna().sum()
print("Null values per column:\n", null_report[null_report > 0] if null_report.sum() else "None")

# drop obvious outliers: units_sold > 99.9th percentile treated as data error, capped not dropped
cap = tx["units_sold"].quantile(0.999)
n_capped = (tx["units_sold"] > cap).sum()
tx["units_sold"] = tx["units_sold"].clip(upper=cap)
tx["revenue"] = np.round(tx["units_sold"] * tx["unit_price"], 2)
print(f"Capped {n_capped} outlier rows at {cap:.0f} units")

# ---------------------------------------------------------------------------
# RFM feature engineering
# ---------------------------------------------------------------------------
snapshot_date = tx["date"].max() + pd.Timedelta(days=1)

rfm = (
    tx.groupby("customer_id")
    .agg(
        recency_days=("date", lambda x: (snapshot_date - x.max()).days),
        frequency=("transaction_id", "nunique"),
        monetary=("revenue", "sum"),
        avg_basket_value=("revenue", "mean"),
        total_units=("units_sold", "sum"),
        distinct_categories=("category", "nunique"),
        first_purchase=("date", "min"),
        last_purchase=("date", "max"),
    )
    .reset_index()
)

# RFM scores (1-5, 5 = best) via quintiles
rfm["R_score"] = pd.qcut(rfm["recency_days"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["RFM_score"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)
rfm["RFM_sum"] = rfm[["R_score", "F_score", "M_score"]].sum(axis=1)

# behavioural / rolling stats
rfm["customer_tenure_days"] = (snapshot_date - rfm["first_purchase"]).dt.days
rfm["purchase_span_days"] = (rfm["last_purchase"] - rfm["first_purchase"]).dt.days.clip(lower=1)
rfm["purchase_rate"] = rfm["frequency"] / rfm["purchase_span_days"]

# churn label: no purchase in the last 90 days relative to snapshot (used later for churn model)
rfm["churned"] = (rfm["recency_days"] > 90).astype(int)

# merge with customer master
features = rfm.merge(customers, on="customer_id", how="left")
features["days_since_signup"] = (snapshot_date - features["signup_date"]).dt.days

features.to_csv(DATA_DIR / "customer_features.csv", index=False)
print("customer_features.csv:", features.shape)
print(features[["recency_days", "frequency", "monetary", "RFM_sum", "churned"]].describe())

# ---------------------------------------------------------------------------
# Daily product-level demand table (used for forecasting) - aggregated network-wide
# ---------------------------------------------------------------------------
daily_demand = (
    tx.groupby(["date", "product_id", "category"])
    .agg(units_sold=("units_sold", "sum"), revenue=("revenue", "sum"))
    .reset_index()
)
daily_demand.to_csv(DATA_DIR / "daily_demand.csv", index=False)
print("daily_demand.csv:", daily_demand.shape)

tx.to_csv(DATA_DIR / "transactions_clean.csv", index=False)
print("Saved cleaned transactions, customer_features, daily_demand")
