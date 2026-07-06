# RetailPulse — AI-Powered Customer Analytics & Demand Forecasting Platform

End-to-end data science pipeline: data generation → cleaning/RFM → customer
segmentation → demand forecasting → churn prediction → inventory optimization →
interactive Streamlit dashboard.

## Project structure

```
retailpulse/
├── data/                      # generated at each pipeline step (gitignored in real repo)
├── models/                    # saved model artifacts + metrics
├── src/
│   ├── 01_generate_data.py        # synthetic retail dataset (no real data was provided)
│   ├── 02_clean_features.py       # cleaning, validation, RFM feature engineering
│   ├── 03_segmentation.py         # K-Means + DBSCAN customer segmentation
│   ├── 04_forecasting.py          # Prophet + Gradient Boosting ensemble forecasting
│   ├── 05_churn_prediction.py     # XGBoost churn model + SHAP explainability
│   └── 06_inventory_optimization.py  # reorder point / order-up-to logic
├── dashboard/
│   └── app.py                 # Streamlit multi-page dashboard
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt

cd src
python 01_generate_data.py
python 02_clean_features.py
python 03_segmentation.py
python 04_forecasting.py
python 05_churn_prediction.py
python 06_inventory_optimization.py

cd ../dashboard
streamlit run app.py
```

## What's real vs. what's simulated

- **No dataset was supplied**, so `01_generate_data.py` builds a synthetic but
  realistic retail dataset: 2 years of daily transactions across 8 stores and
  60 products, 5,000 customers with embedded latent behavior (some customers are
  built to look "at risk" so churn has real signal), weekly/yearly seasonality,
  and a live inventory snapshot. Swap in your real CSVs with matching column
  names and the rest of the pipeline runs unchanged.
- **Prophet + LSTM ensemble (spec) → Prophet + Gradient Boosting ensemble (built)**:
  PyTorch could not be installed in this sandbox (ran out of disk space mid-install).
  Gradient Boosting on lag/calendar features plus Prophet's residual is a standard,
  legitimate substitute for the same "statistical model + ML corrector" pattern.
  To swap in a real LSTM: replace the `GradientBoostingRegressor` block in
  `04_forecasting.py` with a PyTorch/Keras sequence model trained on the same
  lag features, once torch is available in your environment.
- **Kubernetes, Airflow, Prometheus/Grafana, JWT auth, CI/CD** from the original
  spec are infrastructure/deployment concerns, not modeling — they aren't
  implemented here since this is a self-contained sandbox with no cluster. The
  code is structured so each step is a standalone script, which maps cleanly
  onto Airflow tasks or K8s jobs later.

## Honest results (not cherry-picked)

| Model | Metric | Result | Target (spec) |
|---|---|---|---|
| Demand forecast (ensemble) | Avg MAPE, top 15 products | ~15% | ≤ 12% |
| Churn (XGBoost) | AUC-ROC | ~0.87 | ≥ 0.88 |
| Churn (XGBoost) | Precision@Top20% | ~0.17–0.24 | ≥ 0.75 |

The churn precision@top20 gap is mostly a base-rate issue: the synthetic churn
rate is ~4.7%, so even a strong model has limited precision at a fixed top-20%
cutoff. Real transaction data with more separable churn behavior (or a lower/
tuned cutoff, e.g. top-5%) would move this closer to target. The churn label
was deliberately built with a **time-based split** (train on activity before a
cutoff date, label = no purchase in the following 90 days) to avoid leaking the
recency feature directly into the label — an earlier version of this script had
that leak and scored a suspicious 1.00 AUC; this version is the honest number.

## Segments produced (from the synthetic run)

Champions/VIP, Loyal Regulars, Potential Loyalists, Dormant/Lapsing,
At Risk/Churning — 5 segments from K-Means (k=6 by silhouette score, two
adjacent clusters merged in labeling), plus DBSCAN flags ~2% of customers as
outliers/niche behavior.

## Next steps for production

1. Swap synthetic data for real POS/e-commerce exports.
2. Re-run `04_forecasting.py` with an LSTM once torch/GPU is available.
3. Add Airflow DAGs wrapping each `src/*.py` script as a task.
4. Add MLflow tracking calls around model training for versioning.
5. Add Evidently AI drift reports comparing weekly feature distributions.
6. Containerize with Docker, deploy dashboard on Streamlit Cloud/AWS/GCP.
