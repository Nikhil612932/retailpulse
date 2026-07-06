"""
05_churn_prediction.py
Churn classification with XGBoost + SHAP explainability.

IMPORTANT: churn is defined with a proper time-based split to avoid leakage:
    - features are computed using only transactions BEFORE a cutoff date
    - the label = 1 if a customer (active before cutoff) made ZERO purchases
      in the 90-day window AFTER the cutoff
This mirrors a real production setup (train on the past, predict the future)
and avoids the classic mistake of using "days since last purchase" both to
define churn and as a model feature.

Run:
    python 05_churn_prediction.py
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import xgboost as xgb
import shap
import joblib
import json

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

tx = pd.read_csv(DATA_DIR / "transactions_clean.csv", parse_dates=["date"])
customers = pd.read_csv(DATA_DIR / "customers.csv", parse_dates=["signup_date"])

max_date = tx["date"].max()
CUTOFF = max_date - pd.Timedelta(days=90)          # feature window ends here
FUTURE_END = max_date                               # label window: CUTOFF -> max_date (90 days)

hist = tx[tx["date"] <= CUTOFF]
future = tx[(tx["date"] > CUTOFF) & (tx["date"] <= FUTURE_END)]

feat = (
    hist.groupby("customer_id")
    .agg(
        recency_days=("date", lambda x: (CUTOFF - x.max()).days),
        frequency=("transaction_id", "nunique"),
        monetary=("revenue", "sum"),
        avg_basket_value=("revenue", "mean"),
        total_units=("units_sold", "sum"),
        distinct_categories=("category", "nunique"),
        first_purchase=("date", "min"),
    )
    .reset_index()
)
feat["customer_tenure_days"] = (CUTOFF - feat["first_purchase"]).dt.days
feat["purchase_rate"] = feat["frequency"] / feat["customer_tenure_days"].clip(lower=1)

feat = feat.merge(customers, on="customer_id", how="left")
feat["days_since_signup"] = (CUTOFF - feat["signup_date"]).dt.days

purchased_in_future = set(future["customer_id"].unique())
feat["churned"] = (~feat["customer_id"].isin(purchased_in_future)).astype(int)

print(f"Cutoff date: {CUTOFF.date()}  |  Active customers pre-cutoff: {len(feat)}")
print(f"Churn rate (no purchase in following 90 days): {feat['churned'].mean():.3f}")

FEATURES = [
    "recency_days", "frequency", "monetary", "avg_basket_value",
    "total_units", "distinct_categories", "customer_tenure_days",
    "purchase_rate", "days_since_signup", "age", "loyalty_member",
]
TARGET = "churned"

X = feat[FEATURES]
y = feat[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="auc",
    random_state=42,
)
model.fit(X_train, y_train)

y_proba = model.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

auc = roc_auc_score(y_test, y_proba)
n_top20 = int(len(y_test) * 0.2)
top20_idx = np.argsort(-y_proba)[:n_top20]
precision_at_top20 = y_test.values[top20_idx].mean()

print(f"\nAUC-ROC: {auc:.4f}  (target >= 0.88)")
print(f"Precision@top20%: {precision_at_top20:.4f}  (target >= 0.75)")
print("\nClassification report:\n", classification_report(y_test, y_pred))

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
importance = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": mean_abs_shap}).sort_values(
    "mean_abs_shap", ascending=False
)
print("\nTop feature importance (SHAP):\n", importance.head(10))

current_feat = (
    tx.groupby("customer_id")
    .agg(
        recency_days=("date", lambda x: (max_date - x.max()).days),
        frequency=("transaction_id", "nunique"),
        monetary=("revenue", "sum"),
        avg_basket_value=("revenue", "mean"),
        total_units=("units_sold", "sum"),
        distinct_categories=("category", "nunique"),
        first_purchase=("date", "min"),
    )
    .reset_index()
)
current_feat["customer_tenure_days"] = (max_date - current_feat["first_purchase"]).dt.days
current_feat["purchase_rate"] = current_feat["frequency"] / current_feat["customer_tenure_days"].clip(lower=1)
current_feat = current_feat.merge(customers, on="customer_id", how="left")
current_feat["days_since_signup"] = (max_date - current_feat["signup_date"]).dt.days

segments = pd.read_csv(DATA_DIR / "customer_segments.csv")[["customer_id", "segment_label"]]
current_feat = current_feat.merge(segments, on="customer_id", how="left")
current_feat["churn_probability"] = model.predict_proba(current_feat[FEATURES])[:, 1]
current_feat["risk_tier"] = pd.cut(
    current_feat["churn_probability"], bins=[-0.01, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"]
)

current_feat[["customer_id", "segment_label", "churn_probability", "risk_tier"]].to_csv(
    DATA_DIR / "churn_scores.csv", index=False
)
importance.to_csv(DATA_DIR / "churn_feature_importance.csv", index=False)

metrics = {
    "auc_roc": round(float(auc), 4),
    "precision_at_top20": round(float(precision_at_top20), 4),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "churn_rate": round(float(y.mean()), 4),
    "cutoff_date": str(CUTOFF.date()),
}
with open(MODEL_DIR / "churn_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

joblib.dump({"model": model, "features": FEATURES}, MODEL_DIR / "churn_model.pkl")
print("\nSaved churn_scores.csv, churn_feature_importance.csv, churn_model.pkl, churn_metrics.json")
