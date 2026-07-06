"""
06_inventory_optimization.py
Recommends reorder quantities per store/product using forecasted demand,
lead time, and safety stock (classic reorder-point / economic-order-quantity logic).

Run:
    python 06_inventory_optimization.py
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

inventory = pd.read_csv(DATA_DIR / "inventory.csv")
tx = pd.read_csv(DATA_DIR / "transactions_clean.csv", parse_dates=["date"])

# Use trailing 30-day average demand per store/product as the forward demand proxy
# (in production this would be the per-store output of the forecasting model;
# forecasting.py currently forecasts at network level for the top 15 products,
# so here we derive store-level daily run-rate directly from recent history)
recent_cutoff = tx["date"].max() - pd.Timedelta(days=30)
recent_demand = (
    tx[tx["date"] > recent_cutoff]
    .groupby(["store_id", "product_id"])["units_sold"]
    .sum()
    .div(30)
    .reset_index()
    .rename(columns={"units_sold": "forecast_daily_demand"})
)

inv = inventory.merge(recent_demand, on=["store_id", "product_id"], how="left")
inv["forecast_daily_demand"] = inv["forecast_daily_demand"].fillna(inv["avg_daily_sales"])

# Demand variability -> safety stock via a service-level z-score approach (95% service level, z=1.65)
demand_std = (
    tx[tx["date"] > recent_cutoff]
    .groupby(["store_id", "product_id"])["units_sold"]
    .std()
    .reset_index()
    .rename(columns={"units_sold": "demand_std"})
)
inv = inv.merge(demand_std, on=["store_id", "product_id"], how="left")
inv["demand_std"] = inv["demand_std"].fillna(inv["forecast_daily_demand"] * 0.3)

Z_95 = 1.65
inv["dynamic_safety_stock"] = np.round(Z_95 * inv["demand_std"] * np.sqrt(inv["lead_time_days"]), 0)
inv["dynamic_reorder_point"] = np.round(
    inv["forecast_daily_demand"] * inv["lead_time_days"] + inv["dynamic_safety_stock"], 0
)

# Economic-order-quantity-style order-up-to target: cover lead time + 14 days of buffer stock
REVIEW_PERIOD_DAYS = 14
inv["order_up_to_level"] = np.round(
    inv["forecast_daily_demand"] * (inv["lead_time_days"] + REVIEW_PERIOD_DAYS) + inv["dynamic_safety_stock"], 0
)

inv["needs_reorder"] = inv["current_stock"] <= inv["dynamic_reorder_point"]
inv["recommended_order_qty"] = np.where(
    inv["needs_reorder"],
    np.maximum(0, inv["order_up_to_level"] - inv["current_stock"]),
    0,
).round(0)

inv["stockout_risk"] = np.where(
    inv["current_stock"] < inv["forecast_daily_demand"] * inv["lead_time_days"], "High",
    np.where(inv["current_stock"] < inv["dynamic_reorder_point"], "Medium", "Low")
)
inv["overstock_flag"] = inv["current_stock"] > inv["order_up_to_level"] * 1.5

inv["order_value"] = np.round(inv["recommended_order_qty"] * inv["unit_price"], 2)

inv.to_csv(DATA_DIR / "inventory_recommendations.csv", index=False)

n_reorder = inv["needs_reorder"].sum()
n_overstock = inv["overstock_flag"].sum()
total_order_value = inv["order_value"].sum()
high_risk = (inv["stockout_risk"] == "High").sum()

print(f"SKUs needing reorder: {n_reorder} / {len(inv)}")
print(f"SKUs overstocked: {n_overstock}")
print(f"SKUs at HIGH stockout risk: {high_risk}")
print(f"Total recommended order value: ${total_order_value:,.2f}")
print("\nSample recommendations:\n", inv.sort_values("stockout_risk").head(10)[
    ["store_id", "product_id", "current_stock", "forecast_daily_demand",
     "dynamic_reorder_point", "recommended_order_qty", "stockout_risk"]
])
print("\nSaved inventory_recommendations.csv")
