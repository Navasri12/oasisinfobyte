"""
Customer Segmentation for Telco Dataset
Input File: Telco.csv (must be in same folder)
All outputs are saved in the same folder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import os

# ------------------------------------------------
# Load Dataset (file must be in same folder)
# ------------------------------------------------
FILENAME = "Telco.csv"

if not os.path.exists(FILENAME):
    raise FileNotFoundError(f"{FILENAME} not found. Place it in the same directory and run again.")

df = pd.read_csv(FILENAME)
print("Telco Dataset Loaded:", df.shape)

# ------------------------------------------------
# Basic Cleaning
# ------------------------------------------------
df = df.drop_duplicates()
df = df.dropna()         # remove missing values
print("Cleaned Dataset:", df.shape)

# ------------------------------------------------
# Common Telco Columns Detection
# ------------------------------------------------
customer_col = None
for c in df.columns:
    if "customer" in c.lower():
        customer_col = c
        break

if customer_col is None:
    customer_col = df.columns[0]  # fallback to first column

print("Customer ID Column:", customer_col)

# Remove customer ID from features
df_features = df.drop(columns=[customer_col])

# Convert categorical columns → numeric using get_dummies
df_features = pd.get_dummies(df_features, drop_first=True)

# ------------------------------------------------
# Scaling
# ------------------------------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_features)

# ------------------------------------------------
# K-Means Clustering
# ------------------------------------------------
inertia_scores = []
K_RANGE = range(2, 10)

for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(scaled_data)
    inertia_scores.append(km.inertia_)

# Elbow Plot
plt.figure(figsize=(6,4))
plt.plot(K_RANGE, inertia_scores, marker='o')
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.tight_layout()
plt.savefig("Elbow_Telco.png")
plt.close()

print("Saved: Elbow_Telco.png")

# Choose K = 4 (common for customer segmentation)
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(scaled_data)

df["Cluster"] = clusters

# Save cluster results
df.to_csv("Telco_Clusters.csv", index=False)
print("Saved: Telco_Clusters.csv")

# ------------------------------------------------
# PCA for 2D Visualization
# ------------------------------------------------
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)

df["PC1"] = pca_result[:, 0]
df["PC2"] = pca_result[:, 1]

plt.figure(figsize=(7,5))
sns.scatterplot(
    data=df, x="PC1", y="PC2", hue="Cluster",
    palette="Set2", s=50
)
plt.title("Customer Segments (Telco) – PCA Projection")
plt.tight_layout()
plt.savefig("Telco_Clusters_PCA.png")
plt.close()

print("Saved: Telco_Clusters_PCA.png")

# ------------------------------------------------
# Cluster Summary (Mean of each group)
# ------------------------------------------------
cluster_summary = df.groupby("Cluster").mean(numeric_only=True)
cluster_summary.to_csv("Telco_Cluster_Summary.csv")

print("Saved: Telco_Cluster_Summary.csv")

# ------------------------------------------------
# Recommendations
# ------------------------------------------------
recommendations = []

for cid, row in cluster_summary.iterrows():
    if "MonthlyCharges" in df.columns:
        if row["MonthlyCharges"] > df["MonthlyCharges"].mean():
            recommendations.append(f"Cluster {cid}: High-paying premium customers → upsell new plans.")
        else:
            recommendations.append(f"Cluster {cid}: Low-paying customers → offer upgrades and bundles.")

    if "tenure" in df.columns:
        if row["tenure"] < df["tenure"].mean():
            recommendations.append(f"Cluster {cid}: New customers → welcome offers & onboarding.")
        else:
            recommendations.append(f"Cluster {cid}: Long-term customers → loyalty rewards.")

with open("Telco_Recommendations.txt", "w", encoding="utf-8") as f:
    for r in recommendations:
        f.write(r + "\n")

print("Saved: Telco_Recommendations.txt")

# ------------------------------------------------
# Output Summary
# ------------------------------------------------
print("\nFILES GENERATED:")
print("- Telco_Clusters.csv")
print("- Telco_Cluster_Summary.csv")
print("- Telco_Recommendations.txt")
print("- Elbow_Telco.png")
print("- Telco_Clusters_PCA.png")

print("\nCustomer Segmentation Completed Successfully!")
