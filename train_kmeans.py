import pandas as pd
import joblib
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------------
# CREATE MODELS FOLDER
# -------------------------------
os.makedirs("models", exist_ok=True)

# -------------------------------
# LOAD DATA
# -------------------------------
# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data/student_learning_data.csv")  # adjust path if needed

df["score"] = pd.to_numeric(df["score"], errors="coerce")
df = df.dropna()

# -------------------------------
# FEATURES
# -------------------------------
X = df[["score", "time_spent", "attempts"]]

# -------------------------------
# SCALE DATA (IMPORTANT)
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# TRAIN KMEANS
# -------------------------------
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled)
# -------------------------------
# FIND CLUSTER MEAN SCORES
# -------------------------------
df["cluster"] = kmeans.predict(X_scaled)

cluster_means = df.groupby("cluster")["score"].mean().sort_values()

print("\nCluster Means:")
print(cluster_means)

# -------------------------------
# CREATE CORRECT MAPPING
# -------------------------------
sorted_clusters = cluster_means.index.tolist()

level_map = {
    sorted_clusters[0]: "Weak",
    sorted_clusters[1]: "Intermediate",
    sorted_clusters[2]: "Strong"
}

print("\nLevel Mapping:")
print(level_map)

joblib.dump(level_map, "models/level_map.pkl")

# -------------------------------
# SAVE MODELS
# -------------------------------
joblib.dump(kmeans, "models/kmeans.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(level_map, "models/level_map.pkl")

print(" KMeans + Level Mapping saved!")