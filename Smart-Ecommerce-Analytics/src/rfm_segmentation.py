import pandas as pd
import numpy as np
import os
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ----------------------------------------
# 1. PROJECT PATHS
# ----------------------------------------

BASE_DIR = r"D:\Smart-Ecommerce-Analytics\Smart-Ecommerce-Analytics"

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "cleaned_retail_data.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "customer_segments.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# ----------------------------------------
# 2. LOAD DATASET
# ----------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

print("Dataset Shape:", df.shape)


# ----------------------------------------
# 3. CALCULATE RFM VALUES
# ----------------------------------------

print("\nCalculating RFM values...")

# Reference date: one day after the last transaction

reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg({

    "InvoiceDate": lambda x: (
        reference_date - x.max()
    ).days,

    "InvoiceNo": "nunique",

    "TotalAmount": "sum"

})


# Rename columns

rfm.rename(columns={

    "InvoiceDate": "Recency",

    "InvoiceNo": "Frequency",

    "TotalAmount": "Monetary"

}, inplace=True)


print("\nRFM Dataset Preview:")

print(rfm.head())

print("\nRFM Statistics:")

print(rfm.describe())


# ----------------------------------------
# 4. HANDLE SKEWNESS
# ----------------------------------------

print("\nApplying log transformation...")

# Log transformation reduces skewness

rfm_log = np.log1p(rfm[[
    "Recency",
    "Frequency",
    "Monetary"
]])


# ----------------------------------------
# 5. STANDARDIZE DATA
# ----------------------------------------

print("\nScaling RFM values...")

scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm_log)


# ----------------------------------------
# 6. FIND OPTIMAL CLUSTERS
# ----------------------------------------

print("\nCalculating silhouette scores...")

scores = []

for k in range(2, 7):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(rfm_scaled)

    score = silhouette_score(
        rfm_scaled,
        labels
    )

    scores.append(score)

    print(
        f"Clusters: {k}, "
        f"Silhouette Score: {score:.4f}"
    )


# ----------------------------------------
# 7. APPLY K-MEANS
# ----------------------------------------

print("\nApplying K-Means Clustering...")

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)


# ----------------------------------------
# 8. IDENTIFY CUSTOMER SEGMENTS
# ----------------------------------------

cluster_summary = rfm.groupby("Cluster").agg({

    "Recency": "mean",

    "Frequency": "mean",

    "Monetary": "mean"

}).round(2)


print("\nCluster Summary:")

print(cluster_summary)


# Rank clusters by a combined behaviour score.
# Higher frequency and spending are positive.
# Lower recency is positive.

summary = cluster_summary.copy()

summary["ValueScore"] = (
    summary["Frequency"].rank(pct=True)
    + summary["Monetary"].rank(pct=True)
    - summary["Recency"].rank(pct=True)
)

ordered_clusters = summary.sort_values(
    "ValueScore",
    ascending=False
).index.tolist()


segment_names = [
    "High Value Customers",
    "Loyal Customers",
    "Potential Customers",
    "At Risk Customers"
]

segment_mapping = dict(
    zip(ordered_clusters, segment_names)
)

rfm["CustomerSegment"] = rfm["Cluster"].map(
    segment_mapping
)


# ----------------------------------------
# 9. SAVE CUSTOMER SEGMENTS
# ----------------------------------------

rfm.to_csv(OUTPUT_PATH)

print("\nCustomer Segments Saved!")

print(OUTPUT_PATH)


# ----------------------------------------
# 10. SAVE MACHINE LEARNING MODELS
# ----------------------------------------

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "rfm_scaler.pkl")
)

joblib.dump(
    kmeans,
    os.path.join(MODEL_DIR, "kmeans_model.pkl")
)

print("\nModels Saved Successfully!")


# ----------------------------------------
# 11. CUSTOMER SEGMENT DISTRIBUTION
# ----------------------------------------

plt.figure(figsize=(10, 6))

sns.countplot(
    data=rfm,
    x="CustomerSegment",
    order=rfm["CustomerSegment"].value_counts().index
)

plt.title("Customer Segment Distribution")

plt.xlabel("Customer Segment")

plt.ylabel("Number of Customers")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    os.path.join(
        BASE_DIR,
        "data",
        "visualizations",
        "customer_segments.png"
    )
)

plt.show()


# ----------------------------------------
# 12. CUSTOMER CLUSTER VISUALIZATION
# ----------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="CustomerSegment",
    palette="viridis",
    s=60
)

plt.title("Customer Segmentation")

plt.xlabel("Purchase Frequency")

plt.ylabel("Total Spending (£)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        BASE_DIR,
        "data",
        "visualizations",
        "customer_cluster_analysis.png"
    )
)

plt.show()


# ----------------------------------------
# 13. FINAL RESULTS
# ----------------------------------------

print("\n========== FINAL RESULTS ==========")

print("\nTotal Customers:", len(rfm))

print("\nCustomer Segment Counts:")

print(rfm["CustomerSegment"].value_counts())

print("\nFinal Customer Records:")

print(rfm.head(10))

print("\nRFM CUSTOMER SEGMENTATION COMPLETED!")