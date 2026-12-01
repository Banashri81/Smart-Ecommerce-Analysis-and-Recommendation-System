
import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "cleaned_retail_data.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "customer_segments.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading customer transaction data...")

df = pd.read_csv(DATA_PATH)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["CustomerID"] = df["CustomerID"].astype(int)

print("Dataset Shape:", df.shape)
print("Total Customers:", df["CustomerID"].nunique())


# ==========================================
# 3. CALCULATE RFM VALUES
# ==========================================

print("\nCalculating RFM values...")

# Reference date
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# Calculate Recency, Frequency and Monetary
rfm = df.groupby("CustomerID").agg(

    Recency=(
        "InvoiceDate",
        lambda dates: (reference_date - dates.max()).days
    ),

    Frequency=(
        "InvoiceNo",
        "nunique"
    ),

    Monetary=(
        "TotalAmount",
        "sum"
    )

).reset_index()


print("\nRFM Analysis Completed!")

print("\nRFM Sample:")
print(rfm.head())


# ==========================================
# 4. DATA TRANSFORMATION
# ==========================================

print("\nTransforming RFM data...")

rfm_features = rfm[
    ["Recency", "Frequency", "Monetary"]
].copy()

# Log transformation
rfm_log = np.log1p(rfm_features)

# Standardization
scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm_log)

print("RFM Data Standardized Successfully!")


# ==========================================
# 5. APPLY K-MEANS CLUSTERING
# ==========================================

print("\nApplying K-Means Clustering...")

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("K-Means Clustering Completed!")


# ==========================================
# 6. ANALYZE CUSTOMER CLUSTERS
# ==========================================

print("\nAnalyzing customer clusters...")

cluster_summary = rfm.groupby("Cluster").agg(

    Average_Recency=("Recency", "mean"),

    Average_Frequency=("Frequency", "mean"),

    Average_Monetary=("Monetary", "mean"),

    Customer_Count=("CustomerID", "count")

).round(2)


print("\nCluster Summary:")
print(cluster_summary)


# ==========================================
# 7. ASSIGN CUSTOMER SEGMENT NAMES
# ==========================================

print("\nAssigning customer segments...")

# Lower recency is better.
# Higher frequency and monetary values are better.

cluster_summary["RFM_Score"] = (

    -cluster_summary["Average_Recency"].rank(pct=True)

    + cluster_summary["Average_Frequency"].rank(pct=True)

    + cluster_summary["Average_Monetary"].rank(pct=True)

)

# Sort clusters from lowest to highest RFM score
ranked_clusters = cluster_summary[
    "RFM_Score"
].sort_values().index.tolist()


segment_names = [
    "At Risk",
    "Potential Customers",
    "Loyal Customers",
    "Champions"
]

# Map cluster numbers to segment names
segment_mapping = {

    cluster: segment_names[index]

    for index, cluster in enumerate(ranked_clusters)

}

rfm["Segment"] = rfm["Cluster"].map(segment_mapping)


# ==========================================
# 8. SAVE CUSTOMER SEGMENTATION
# ==========================================

print("\nSaving customer segmentation results...")

rfm.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================
# 9. DISPLAY FINAL RESULTS
# ==========================================

print("\n========== CUSTOMER SEGMENT RESULTS ==========")

print("\nSegment Distribution:")

print(
    rfm["Segment"].value_counts()
)

print("\nFinal Customer Data:")

print(
    rfm.head(10).to_string(index=False)
)

print("\nCluster Performance:")

print(cluster_summary)

print("\nFile Saved Successfully:")
print(OUTPUT_PATH)

print("\nCUSTOMER SEGMENTATION COMPLETED!")
