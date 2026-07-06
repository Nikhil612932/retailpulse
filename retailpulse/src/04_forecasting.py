"""
04_forecasting.py
Hybrid demand forecasting: Prophet (trend/seasonality) + Gradient Boosting
(residual/feature-based correction) ensemble, evaluated with MAPE.

NOTE: The original spec called for a Prophet + LSTM ensemble. PyTorch could not
be installed in this environment (disk constraints), so a GradientBoostingRegressor
trained on lag/calendar features is used as the second ensemble member instead -
this is a standard, well-documented substitute for the same "statistical model +
ML residual learner" pattern and is easy to swap for an LSTM later (see README).

Run:
    python 04_forecasting.py
"""
import pandas as pd
import numpy as np
from pathlib import Path
from prophet import Prophet
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error
import joblib
import logging

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

daily = pd.read_csv(DATA_DIR / "daily_demand.csv", parse_dates=["date"])

# Aggregate to network-wide daily demand per product (forecast at product level)
product_daily = (
    daily.groupby(["date", "product_id"])["units_sold"].sum().reset_index()
)

TEST_DAYS = 30
FORECAST_HORIZON = 30

results = []
forecasts_all = []

top_products = (
    product_daily.groupby("product_id")["units_sold"].sum().sort_values(ascending=False).head(15).index
)

for pid in top_products:
    series = product_daily[product_daily["product_id"] == pid].sort_values("date").reset_index(drop=True)
    if len(series) < 120:
        continue

    train = series.iloc[:-TEST_DAYS].copy()
    test = series.iloc[-TEST_DAYS:].copy()

    # ---- Prophet baseline ----
    prophet_df = train.rename(columns={"date": "ds", "units_sold": "y"})[["ds", "y"]]
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.1,
    )
    m.fit(prophet_df)

    future = m.make_future_dataframe(periods=TEST_DAYS + FORECAST_HORIZON)
    prophet_fc = m.predict(future)[["ds", "yhat"]]

    # ---- Gradient Boosting on lag/calendar features (residual learner) ----
    full = series.copy()
    full["dow"] = full["date"].dt.dayofweek
    full["month"] = full["date"].dt.month
    full["lag_7"] = full["units_sold"].shift(7)
    full["lag_14"] = full["units_sold"].shift(14)
    full["rolling_mean_7"] = full["units_sold"].shift(1).rolling(7).mean()
    full = full.merge(prophet_fc.rename(columns={"ds": "date"}), on="date", how="left")
    full["residual"] = full["units_sold"] - full["yhat"]
    full = full.dropna()

    feat_cols = ["dow", "month", "lag_7", "lag_14", "rolling_mean_7", "yhat"]
    train_feat = full[full["date"] < test["date"].min()]
    test_feat = full[full["date"] >= test["date"].min()]

    if len(train_feat) < 30 or len(test_feat) == 0:
        continue

    gbr = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    gbr.fit(train_feat[feat_cols], train_feat["residual"])

    test_feat = test_feat.copy()
    test_feat["residual_pred"] = gbr.predict(test_feat[feat_cols])
    test_feat["ensemble_pred"] = np.maximum(0, test_feat["yhat"] + test_feat["residual_pred"])

    mape_prophet = mean_absolute_percentage_error(
        test_feat["units_sold"].clip(lower=1), test_feat["yhat"].clip(lower=0.1)
    )
    mape_ensemble = mean_absolute_percentage_error(
        test_feat["units_sold"].clip(lower=1), test_feat["ensemble_pred"].clip(lower=0.1)
    )

    results.append({
        "product_id": pid,
        "mape_prophet": round(mape_prophet * 100, 2),
        "mape_ensemble": round(mape_ensemble * 100, 2),
        "n_test_days": len(test_feat),
    })

    forecasts_all.append(test_feat[["date", "product_id", "units_sold", "yhat", "ensemble_pred"]])

results_df = pd.DataFrame(results).sort_values("mape_ensemble")
forecasts_df = pd.concat(forecasts_all, ignore_index=True)

results_df.to_csv(DATA_DIR / "forecast_eval.csv", index=False)
forecasts_df.to_csv(DATA_DIR / "forecast_results.csv", index=False)

print(results_df)
print(f"\nAvg MAPE (Prophet only):      {results_df['mape_prophet'].mean():.2f}%")
print(f"Avg MAPE (Prophet+GBR ensemble): {results_df['mape_ensemble'].mean():.2f}%")
print(f"Target from spec: MAPE <= 12%")
