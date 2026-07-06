"""
03_segmentation.py
RFM + behavioural customer segmentation using K-Means (primary) and DBSCAN (outlier/niche detection).

Run:
    python 03_segmentation.py
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import joblib

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "customer_features.csv")

FEATURES = ["recency_days", "frequency", "monetary", "avg_basket_value",
            "distinct_categories", "purchase_rate", "customer_tenure_days"]

X = df[FEATURES].copy()
# log-transform skewed monetary/frequency features
for col in ["monetary", "frequency", "avg_basket_value"]:
    X[col] = np.log1p(X[col])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------------------------
# K-Means: pick k via silhouette score across a small range, target 6-8 segments
# ---------------------------------------------------------------------------
best_k, best_score, best_model = None, -1, None
for k in range(4, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"k={k}  silhouette={score:.4f}")
    if score > best_score:
        best_k, best_score, best_model = k, score, km

print(f"\nSelected k={best_k} (silhouette={best_score:.4f})")
df["kmeans_cluster"] = best_model.predict(X_scaled)

# ---------------------------------------------------------------------------
# DBSCAN: identify dense micro-segments / noise (niche or highly unusual customers)
# ---------------------------------------------------------------------------
dbscan = DBSCAN(eps=1.2, min_samples=15)
df["dbscan_cluster"] = dbscan.fit_predict(X_scaled)
n_noise = (df["dbscan_cluster"] == -1).sum()
n_clusters_db = len(set(df["dbscan_cluster"])) - (1 if -1 in df["dbscan_cluster"].values else 0)
print(f"DBSCAN found {n_clusters_db} dense clusters + {n_noise} noise/outlier points")

# ---------------------------------------------------------------------------
# Business interpretation of K-Means clusters
# ---------------------------------------------------------------------------
profile = df.groupby("kmeans_cluster")[FEATURES + ["churned"]].mean().round(1)
profile["customer_count"] = df.groupby("kmeans_cluster").size()
profile = profile.sort_values("monetary", ascending=False)


monetary_rank = profile["monetary"].rank(ascending=False)
recency_rank = profile["recency_days"].rank(ascending=True)   # 1 = most recent
freq_rank = profile["frequency"].rank(ascending=False)
tenure_rank = profile["customer_tenure_days"].rank(ascending=True)  # 1 = newest


def label_segment(cluster_id):
    row = profile.loc[cluster_id]
    if row["churned"] > 0.25:
        return "At Risk / Churning"
    if monetary_rank[cluster_id] == 1 and freq_rank[cluster_id] <= 2:
        return "Champions / VIP"
    if tenure_rank[cluster_id] == 1 and row["recency_days"] < profile["recency_days"].median():
        return "New Customers"
    if recency_rank[cluster_id] <= 2 and freq_rank[cluster_id] <= 3:
        return "Loyal Regulars"
    if row["recency_days"] > profile["recency_days"].quantile(0.7):
        return "Dormant / Lapsing"
    if row["monetary"] < profile["monetary"].quantile(0.3):
        return "Price-Sensitive / Low Value"
    return "Potential Loyalists"


profile["segment_label"] = [label_segment(c) for c in profile.index]
print("\nSegment profile:\n", profile)

label_map = profile["segment_label"].to_dict()
df["segment_label"] = df["kmeans_cluster"].map(label_map)

# save
df.to_csv(DATA_DIR / "customer_segments.csv", index=False)
profile.to_csv(DATA_DIR / "segment_profile.csv")
joblib.dump({"scaler": scaler, "kmeans": best_model, "features": FEATURES}, MODEL_DIR / "segmentation_model.pkl")

print("\nSaved customer_segments.csv, segment_profile.csv, segmentation_model.pkl")
print("\nFinal segment sizes:\n", df["segment_label"].value_counts())
