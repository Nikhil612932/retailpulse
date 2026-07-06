"""
RetailPulse Dashboard - Streamlit
Run with:  streamlit run app.py   (from the dashboard/ folder)
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

st.set_page_config(page_title="RetailPulse", page_icon="📊", layout="wide")


@st.cache_data
def load_data():
    return {
        "transactions": pd.read_csv(DATA_DIR / "transactions_clean.csv", parse_dates=["date"]),
        "segments": pd.read_csv(DATA_DIR / "customer_segments.csv"),
        "segment_profile": pd.read_csv(DATA_DIR / "segment_profile.csv"),
        "churn_scores": pd.read_csv(DATA_DIR / "churn_scores.csv"),
        "churn_importance": pd.read_csv(DATA_DIR / "churn_feature_importance.csv"),
        "forecast_eval": pd.read_csv(DATA_DIR / "forecast_eval.csv"),
        "forecast_results": pd.read_csv(DATA_DIR / "forecast_results.csv", parse_dates=["date"]),
        "inventory": pd.read_csv(DATA_DIR / "inventory_recommendations.csv"),
        "daily_demand": pd.read_csv(DATA_DIR / "daily_demand.csv", parse_dates=["date"]),
    }


try:
    data = load_data()
except FileNotFoundError as e:
    st.error(f"Missing data file: {e}. Run the pipeline scripts in src/ first (01 through 06).")
    st.stop()

with open(MODEL_DIR / "churn_metrics.json") as f:
    churn_metrics = json.load(f)

st.sidebar.title("📊 RetailPulse")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Customer Segmentation", "Churn Risk", "Demand Forecasting", "Inventory Optimization"],
)
st.sidebar.markdown("---")
st.sidebar.caption("AI-Powered Customer Analytics & Demand Forecasting Platform")

tx = data["transactions"]

# ============================================================================
# OVERVIEW
# ============================================================================
if page == "Overview":
    st.title("RetailPulse — Executive Overview")

    total_revenue = tx["revenue"].sum()
    total_customers = data["segments"]["customer_id"].nunique()
    total_transactions = tx["transaction_id"].nunique()
    high_risk_customers = (data["churn_scores"]["risk_tier"] == "High").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${total_revenue:,.0f}")
    c2.metric("Active Customers", f"{total_customers:,}")
    c3.metric("Total Transactions", f"{total_transactions:,}")
    c4.metric("High Churn-Risk Customers", f"{high_risk_customers:,}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Revenue Trend (Daily)")
        daily_rev = tx.groupby("date")["revenue"].sum().reset_index()
        daily_rev["revenue_7d_avg"] = daily_rev["revenue"].rolling(7).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_rev["date"], y=daily_rev["revenue"], name="Daily Revenue",
                                  line=dict(color="lightgray", width=1)))
        fig.add_trace(go.Scatter(x=daily_rev["date"], y=daily_rev["revenue_7d_avg"], name="7-day Avg",
                                  line=dict(color="#4C6EF5", width=2)))
        fig.update_layout(height=350, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Revenue by Category")
        cat_rev = tx.groupby("category")["revenue"].sum().sort_values(ascending=True).reset_index()
        fig = px.bar(cat_rev, x="revenue", y="category", orientation="h", color="revenue",
                     color_continuous_scale="Blues")
        fig.update_layout(height=350, margin=dict(t=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Customer Segments")
        seg_counts = data["segments"]["segment_label"].value_counts().reset_index()
        seg_counts.columns = ["segment", "count"]
        fig = px.pie(seg_counts, names="segment", values="count", hole=0.45)
        fig.update_layout(height=350, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Model Performance Summary")
        st.metric("Churn Model AUC-ROC", churn_metrics["auc_roc"], help="Target: ≥ 0.88")
        st.metric("Precision @ Top 20% Risk", churn_metrics["precision_at_top20"], help="Target: ≥ 0.75")
        avg_mape = data["forecast_eval"]["mape_ensemble"].mean()
        st.metric("Avg Forecast MAPE (top products)", f"{avg_mape:.1f}%", help="Target: ≤ 12%")
        st.caption(f"Churn model evaluated on data as of cutoff {churn_metrics['cutoff_date']}, "
                   "predicting purchase activity 90 days forward.")

# ============================================================================
# CUSTOMER SEGMENTATION
# ============================================================================
elif page == "Customer Segmentation":
    st.title("Customer Segmentation (RFM + K-Means)")

    profile = data["segment_profile"]
    st.subheader("Segment Profiles")
    st.dataframe(profile.style.format(precision=1), use_container_width=True)

    seg = data["segments"]
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Recency vs Frequency by Segment")
        sample = seg.sample(min(2000, len(seg)), random_state=1)
        fig = px.scatter(sample, x="recency_days", y="frequency", color="segment_label",
                          opacity=0.6, hover_data=["monetary"])
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Monetary Value Distribution by Segment")
        fig = px.box(seg, x="segment_label", y="monetary", color="segment_label")
        fig.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Explore a Segment")
    chosen = st.selectbox("Segment", sorted(seg["segment_label"].unique()))
    st.dataframe(
        seg[seg["segment_label"] == chosen][
            ["customer_id", "recency_days", "frequency", "monetary", "RFM_score", "churned"]
        ].head(50),
        use_container_width=True,
    )

# ============================================================================
# CHURN RISK
# ============================================================================
elif page == "Churn Risk":
    st.title("Churn Prediction & At-Risk Customers")

    c1, c2, c3 = st.columns(3)
    c1.metric("AUC-ROC", churn_metrics["auc_roc"])
    c2.metric("Precision@Top20%", churn_metrics["precision_at_top20"])
    c3.metric("Overall Churn Rate (train)", f"{churn_metrics['churn_rate']*100:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Risk Tier Distribution")
        risk_counts = data["churn_scores"]["risk_tier"].value_counts().reset_index()
        risk_counts.columns = ["risk_tier", "count"]
        fig = px.bar(risk_counts, x="risk_tier", y="count", color="risk_tier",
                     color_discrete_map={"Low": "#40C057", "Medium": "#FAB005", "High": "#FA5252"})
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Top Churn Drivers (SHAP)")
        imp = data["churn_importance"].head(8)
        fig = px.bar(imp, x="mean_abs_shap", y="feature", orientation="h")
        fig.update_layout(height=350, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("High-Risk Customer List")
    risk_filter = st.multiselect("Filter by risk tier", ["High", "Medium", "Low"], default=["High"])
    filtered = data["churn_scores"][data["churn_scores"]["risk_tier"].isin(risk_filter)].sort_values(
        "churn_probability", ascending=False
    )
    st.dataframe(filtered.head(200), use_container_width=True)
    st.download_button(
        "Export filtered list (CSV)",
        filtered.to_csv(index=False).encode(),
        file_name="at_risk_customers.csv",
        mime="text/csv",
    )

# ============================================================================
# DEMAND FORECASTING
# ============================================================================
elif page == "Demand Forecasting":
    st.title("Demand Forecasting (Prophet + Gradient Boosting Ensemble)")
    st.caption(
        "Note: spec called for Prophet + LSTM. PyTorch could not be installed in this sandbox "
        "(disk constraints) so a Gradient Boosting residual-learner substitutes for the LSTM here."
    )

    eval_df = data["forecast_eval"]
    c1, c2 = st.columns(2)
    c1.metric("Avg MAPE — Prophet only", f"{eval_df['mape_prophet'].mean():.2f}%")
    c2.metric("Avg MAPE — Ensemble", f"{eval_df['mape_ensemble'].mean():.2f}%", help="Target ≤ 12%")

    st.subheader("Per-Product Forecast Accuracy")
    st.dataframe(eval_df, use_container_width=True)

    st.subheader("Forecast vs Actual")
    products = data["forecast_results"]["product_id"].unique()
    chosen_prod = st.selectbox("Product", sorted(products))
    fdf = data["forecast_results"][data["forecast_results"]["product_id"] == chosen_prod]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fdf["date"], y=fdf["units_sold"], name="Actual", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=fdf["date"], y=fdf["yhat"], name="Prophet", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=fdf["date"], y=fdf["ensemble_pred"], name="Ensemble", line=dict(dash="dash")))
    fig.update_layout(height=420, title=f"{chosen_prod} — last 30 days (holdout)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Historical Demand (full series)")
    hist = data["daily_demand"][data["daily_demand"]["product_id"] == chosen_prod]
    fig2 = px.line(hist, x="date", y="units_sold", title=f"{chosen_prod} full history")
    fig2.update_layout(height=300)
    st.plotly_chart(fig2, use_container_width=True)

# ============================================================================
# INVENTORY OPTIMIZATION
# ============================================================================
elif page == "Inventory Optimization":
    st.title("Inventory Optimization & Reorder Recommendations")

    inv = data["inventory"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SKUs Needing Reorder", int(inv["needs_reorder"].sum()))
    c2.metric("High Stockout Risk SKUs", int((inv["stockout_risk"] == "High").sum()))
    c3.metric("Overstocked SKUs", int(inv["overstock_flag"].sum()))
    c4.metric("Total Recommended Order Value", f"${inv['order_value'].sum():,.0f}")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stockout Risk by Category")
        risk_cat = inv.groupby(["category", "stockout_risk"]).size().reset_index(name="count")
        fig = px.bar(risk_cat, x="category", y="count", color="stockout_risk", barmode="stack",
                     color_discrete_map={"Low": "#40C057", "Medium": "#FAB005", "High": "#FA5252"})
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Order Value by Store")
        store_val = inv.groupby("store_id")["order_value"].sum().reset_index()
        fig = px.bar(store_val, x="store_id", y="order_value", color="order_value",
                     color_continuous_scale="Reds")
        fig.update_layout(height=400, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Reorder Recommendations — What-If Filter")
    store_filter = st.multiselect("Store", sorted(inv["store_id"].unique()), default=list(sorted(inv["store_id"].unique()))[:3])
    risk_filter2 = st.multiselect("Stockout risk", ["High", "Medium", "Low"], default=["High", "Medium"])

    filtered_inv = inv[inv["store_id"].isin(store_filter) & inv["stockout_risk"].isin(risk_filter2)]
    st.dataframe(
        filtered_inv[[
            "store_id", "product_id", "category", "current_stock", "forecast_daily_demand",
            "lead_time_days", "dynamic_reorder_point", "recommended_order_qty", "stockout_risk", "order_value"
        ]].sort_values("order_value", ascending=False),
        use_container_width=True,
    )
    st.download_button(
        "Export recommendations (CSV)",
        filtered_inv.to_csv(index=False).encode(),
        file_name="inventory_recommendations.csv",
        mime="text/csv",
    )
