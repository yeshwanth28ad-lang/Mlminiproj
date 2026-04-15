# ============================================================
#   Customer Segmentation using K-Means Clustering
#   Dataset: Mall Customers (Kaggle)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# ── Style ────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']

# ============================================================
# 1. LOAD & EXPLORE DATA
# ============================================================
df = pd.read_csv('mall_customers.csv')

print("=" * 55)
print("   CUSTOMER SEGMENTATION — Mall Customers Dataset")
print("=" * 55)
print(f"\n📦 Shape       : {df.shape}")
print(f"🔍 Null values : {df.isnull().sum().sum()}")
print("\n📊 First 5 rows:")
print(df.head())
print("\n📈 Statistics:")
print(df.describe())

# ============================================================
# 2. PREPROCESSING
# ============================================================
# Encode Gender
df['Gender_Encoded'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Select features for clustering (Annual Income & Spending Score)
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# 3. ELBOW METHOD — Find Optimal K
# ============================================================
inertia = []
silhouette = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
    silhouette.append(silhouette_score(X_scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Finding Optimal Number of Clusters', fontsize=15, fontweight='bold')

# Elbow
axes[0].plot(K_range, inertia, 'bo-', linewidth=2, markersize=7)
axes[0].axvline(x=5, color='red', linestyle='--', alpha=0.7, label='Optimal K=5')
axes[0].set_title('Elbow Method')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia (WCSS)')
axes[0].legend()

# Silhouette
axes[1].plot(K_range, silhouette, 'gs-', linewidth=2, markersize=7)
axes[1].axvline(x=5, color='red', linestyle='--', alpha=0.7, label='Optimal K=5')
axes[1].set_title('Silhouette Score')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].legend()

plt.tight_layout()
plt.savefig('elbow_silhouette.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Optimal K = 5 (based on Elbow + Silhouette)")

# ============================================================
# 4. TRAIN K-MEANS (K=5)
# ============================================================
K = 5
kmeans = KMeans(n_clusters=K, init='k-means++', random_state=42, n_init=10)
kmeans.fit(X_scaled)

df['Cluster'] = kmeans.labels_

# Silhouette score
score = silhouette_score(X_scaled, kmeans.labels_)
print(f"\n🏅 Silhouette Score (K=5): {score:.4f}")

# ============================================================
# 5. CLUSTER VISUALIZATION
# ============================================================
# Get centroids in original scale
centroids_scaled = kmeans.cluster_centers_
centroids_orig = scaler.inverse_transform(centroids_scaled)

fig, ax = plt.subplots(figsize=(10, 7))

cluster_labels = {
    0: 'Low Income\nLow Spend',
    1: 'High Income\nLow Spend',
    2: 'Moderate\nAll-Round',
    3: 'Low Income\nHigh Spend',
    4: 'High Income\nHigh Spend'
}

for i in range(K):
    mask = df['Cluster'] == i
    ax.scatter(
        df.loc[mask, 'Annual Income (k$)'],
        df.loc[mask, 'Spending Score (1-100)'],
        c=COLORS[i], label=f'Cluster {i+1}: {cluster_labels[i].replace(chr(10)," ")}',
        s=80, alpha=0.8, edgecolors='white', linewidths=0.5
    )

# Centroids
ax.scatter(
    centroids_orig[:, 0], centroids_orig[:, 1],
    c='black', marker='X', s=250, zorder=5, label='Centroids'
)

ax.set_title('Customer Segments — K-Means Clustering (K=5)',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Annual Income (k$)', fontsize=12)
ax.set_ylabel('Spending Score (1-100)', fontsize=12)
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout()
plt.savefig('customer_clusters.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 6. CLUSTER ANALYSIS
# ============================================================
print("\n" + "=" * 55)
print("   CLUSTER SUMMARY")
print("=" * 55)

summary = df.groupby('Cluster').agg(
    Count=('CustomerID', 'count'),
    Avg_Age=('Age', 'mean'),
    Avg_Income=('Annual Income (k$)', 'mean'),
    Avg_Spending=('Spending Score (1-100)', 'mean')
).round(1)
print(summary)

# Distribution plots
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Feature Distribution Across Clusters', fontsize=14, fontweight='bold')

features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
for ax, feat in zip(axes, features):
    for i in range(K):
        subset = df[df['Cluster'] == i][feat]
        ax.hist(subset, bins=10, alpha=0.6, color=COLORS[i], label=f'C{i+1}')
    ax.set_title(feat)
    ax.set_xlabel(feat)
    ax.set_ylabel('Count')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('cluster_distributions.png', dpi=150, bbox_inches='tight')
plt.show()

# Gender split
fig, ax = plt.subplots(figsize=(8, 5))
gender_cluster = df.groupby(['Cluster', 'Gender']).size().unstack()
gender_cluster.plot(kind='bar', ax=ax, color=['#3498DB', '#E74C3C'],
                    edgecolor='white', width=0.6)
ax.set_title('Gender Distribution per Cluster', fontsize=13, fontweight='bold')
ax.set_xlabel('Cluster')
ax.set_ylabel('Count')
ax.set_xticklabels([f'C{i+1}' for i in range(K)], rotation=0)
ax.legend(['Female', 'Male'])
plt.tight_layout()
plt.savefig('gender_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# Save results
df.to_csv('mall_customers_segmented.csv', index=False)
print("\n✅ Results saved to 'mall_customers_segmented.csv'")
print("✅ Plots saved: elbow_silhouette.png, customer_clusters.png,")
print("                cluster_distributions.png, gender_distribution.png")
print("\n🎉 Project Complete!")