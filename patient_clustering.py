import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# ========= Step 1: Load dataset =========
data = pd.read_csv("data/patient_data_3500.csv")
print("Dataset loaded successfully!")
print(data.head())

# ========= Step 2: Scale numerical features =========
scaler = StandardScaler()
scaled = scaler.fit_transform(data)

# ========= Step 3: K-Means clustering =========
kmeans = KMeans(n_clusters=3, n_init=20, random_state=123)
kmeans_labels = kmeans.fit_predict(scaled)
kmeans_score = silhouette_score(scaled, kmeans_labels)
print(f"K-Means Silhouette Score: {round(kmeans_score, 4)}")

# ========= Step 4: Gaussian Mixture (EM) =========
gmm = GaussianMixture(n_components=3, random_state=123)
gmm_labels = gmm.fit_predict(scaled)
gmm_score = silhouette_score(scaled, gmm_labels)
print(f"GMM Silhouette Score: {round(gmm_score, 4)}")
print(f"GMM AIC: {round(gmm.aic(scaled), 2)}")
print(f"GMM BIC: {round(gmm.bic(scaled), 2)}")

# ========= Step 5: Save cluster results =========
data['Cluster_KMeans'] = kmeans_labels
data['Cluster_EM'] = gmm_labels
data.to_csv("patient_data_clusters_3500.csv", index=False)
print("Clustered data saved to patient_data_clusters_3500.csv")

# ========= Step 6: PCA visualization =========
pca = PCA(n_components=2)
reduced = pca.fit_transform(scaled)

plt.figure(figsize=(12, 5))

# K-Means Plot
plt.subplot(1, 2, 1)
plt.scatter(reduced[:, 0], reduced[:, 1], c=kmeans_labels, cmap='coolwarm', s=20)
plt.title("K-Means Clustering")

# GMM Plot
plt.subplot(1, 2, 2)
plt.scatter(reduced[:, 0], reduced[:, 1], c=gmm_labels, cmap='Accent', s=20)
plt.title("GMM Clustering")

plt.tight_layout()
plt.savefig("cluster_comparison_3500.png")
plt.show()