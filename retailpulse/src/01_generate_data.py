"""
01_generate_data.py
Generates a realistic synthetic retail dataset since no real dataset was provided.
Produces three CSVs under ../data/:
    - transactions.csv  (~ 2 years of daily sales across stores/products)
    - customers.csv      (customer master with signup info)
    - inventory.csv       (current stock levels per store/product)

Run:
    python 01_generate_data.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

np.random.seed(42)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Master dimensions
# ---------------------------------------------------------------------------
N_CUSTOMERS = 5000
N_PRODUCTS = 60
N_STORES = 8
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 12, 31)
DATE_RANGE = pd.date_range(START_DATE, END_DATE, freq="D")

CATEGORIES = ["Grocery", "Electronics", "Apparel", "Home & Kitchen",
              "Beauty", "Sports", "Toys", "Beverages"]

# Products with category, base price, base daily demand, seasonality amplitude
products = []
for pid in range(1, N_PRODUCTS + 1):
    cat = np.random.choice(CATEGORIES)
    base_price = np.round(np.random.uniform(3, 250), 2)
    base_demand = np.random.uniform(3, 40)          # avg units/day/store
    season_amp = np.random.uniform(0.1, 0.6)         # seasonal swing
    trend = np.random.uniform(-0.0003, 0.0007)       # slow growth/decline
    products.append({
        "product_id": f"P{pid:03d}",
        "category": cat,
        "unit_price": base_price,
        "base_demand": base_demand,
        "season_amp": season_amp,
        "trend": trend,
    })
products_df = pd.DataFrame(products)

stores = [f"S{sid:02d}" for sid in range(1, N_STORES + 1)]
store_multiplier = {s: np.random.uniform(0.6, 1.6) for s in stores}

# ---------------------------------------------------------------------------
# 2. Customers
# ---------------------------------------------------------------------------
signup_dates = pd.to_datetime(
    np.random.choice(pd.date_range(START_DATE, END_DATE - timedelta(days=30)), N_CUSTOMERS)
)
segments_hint = np.random.choice(
    ["low_value", "regular", "high_value", "at_risk"],
    size=N_CUSTOMERS, p=[0.35, 0.35, 0.15, 0.15]
)
customers_df = pd.DataFrame({
    "customer_id": [f"C{cid:05d}" for cid in range(1, N_CUSTOMERS + 1)],
    "signup_date": signup_dates,
    "home_store": np.random.choice(stores, N_CUSTOMERS),
    "age": np.random.randint(18, 75, N_CUSTOMERS),
    "gender": np.random.choice(["M", "F", "Other"], N_CUSTOMERS, p=[0.47, 0.47, 0.06]),
    "loyalty_member": np.random.choice([0, 1], N_CUSTOMERS, p=[0.4, 0.6]),
    "_segment_hint": segments_hint,   # ground truth latent behaviour, used only to shape simulation
})

# ---------------------------------------------------------------------------
# 3. Transactions (this is the heavy simulation)
# ---------------------------------------------------------------------------
# For performance we simulate per-product daily total demand across stores,
# then generate individual transactions by sampling customers who purchased.

rows = []
day_index = np.arange(len(DATE_RANGE))

# weekly seasonality multiplier (Mon=0 ... Sun=6) - weekend uplift
dow_multiplier = np.array([0.9, 0.85, 0.9, 0.95, 1.1, 1.35, 1.25])

for _, prod in products_df.iterrows():
    # yearly seasonality via sine wave + slow trend + weekly pattern + noise
    yearly = 1 + prod["season_amp"] * np.sin(2 * np.pi * (day_index % 365) / 365 + np.random.uniform(0, 2 * np.pi))
    trend_component = 1 + prod["trend"] * day_index
    dow = dow_multiplier[DATE_RANGE.dayofweek]
    noise = np.random.normal(1, 0.12, len(DATE_RANGE))
    daily_demand = np.maximum(
        0, prod["base_demand"] * yearly * trend_component * dow * noise
    )

    for store in stores:
        store_demand = daily_demand * store_multiplier[store]
        units_sold = np.random.poisson(np.maximum(store_demand, 0.05))
        for d, u in zip(DATE_RANGE, units_sold):
            if u > 0:
                rows.append((d, store, prod["product_id"], prod["category"], u, prod["unit_price"]))

transactions_raw = pd.DataFrame(
    rows, columns=["date", "store_id", "product_id", "category", "units_sold", "unit_price"]
)

# Attach a purchasing customer to each transaction line (weighted by segment behaviour)
seg_weights = {"low_value": 0.5, "regular": 1.0, "high_value": 2.2, "at_risk": 0.6}
cust_weights = customers_df["_segment_hint"].map(seg_weights).values
cust_weights = cust_weights / cust_weights.sum()

transactions_raw["customer_id"] = np.random.choice(
    customers_df["customer_id"], size=len(transactions_raw), p=cust_weights
)

# at_risk customers should have declining recency -> drop their purchase probability after mid-2025
at_risk_ids = set(customers_df.loc[customers_df["_segment_hint"] == "at_risk", "customer_id"])
mask_late = (transactions_raw["date"] > "2025-06-01") & (transactions_raw["customer_id"].isin(at_risk_ids))
drop_frac = 0.8
drop_idx = transactions_raw[mask_late].sample(frac=drop_frac, random_state=1).index
transactions_raw = transactions_raw.drop(index=drop_idx)

transactions_raw["revenue"] = np.round(transactions_raw["units_sold"] * transactions_raw["unit_price"], 2)
transactions_raw["transaction_id"] = np.arange(1, len(transactions_raw) + 1)
transactions_raw = transactions_raw[[
    "transaction_id", "date", "customer_id", "store_id", "product_id",
    "category", "units_sold", "unit_price", "revenue"
]].sort_values("date").reset_index(drop=True)

customers_df = customers_df.drop(columns=["_segment_hint"])

# ---------------------------------------------------------------------------
# 4. Inventory snapshot (current stock as of END_DATE)
# ---------------------------------------------------------------------------
inv_rows = []
avg_daily_by_prod_store = (
    transactions_raw.groupby(["store_id", "product_id"])["units_sold"]
    .mean()
    .reset_index()
    .rename(columns={"units_sold": "avg_daily_sales"})
)
for _, r in avg_daily_by_prod_store.iterrows():
    lead_time_days = np.random.randint(2, 14)
    safety_stock = np.round(r["avg_daily_sales"] * np.random.uniform(3, 7), 0)
    current_stock = max(0, np.round(r["avg_daily_sales"] * np.random.uniform(1, 20) + np.random.normal(0, 5), 0))
    reorder_point = np.round(r["avg_daily_sales"] * lead_time_days + safety_stock, 0)
    inv_rows.append({
        "store_id": r["store_id"],
        "product_id": r["product_id"],
        "current_stock": int(current_stock),
        "avg_daily_sales": round(r["avg_daily_sales"], 2),
        "lead_time_days": lead_time_days,
        "safety_stock": int(safety_stock),
        "reorder_point": int(reorder_point),
    })
inventory_df = pd.DataFrame(inv_rows)
inventory_df = inventory_df.merge(products_df[["product_id", "unit_price", "category"]], on="product_id")

# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
transactions_raw.to_csv(DATA_DIR / "transactions.csv", index=False)
customers_df.to_csv(DATA_DIR / "customers.csv", index=False)
inventory_df.to_csv(DATA_DIR / "inventory.csv", index=False)

print(f"transactions.csv : {transactions_raw.shape}")
print(f"customers.csv    : {customers_df.shape}")
print(f"inventory.csv    : {inventory_df.shape}")
print("Saved to", DATA_DIR)
