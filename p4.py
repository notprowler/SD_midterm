import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import haversine_distances
from sklearn.cluster import AgglomerativeClustering
from math import radians

# Step 1: Load and Filter Data

# URL to the raw CSV file
url = "https://gist.githubusercontent.com/jlewis8756/6b83a54351e91012b9fd541356a347c9/raw"

print(f"Downloading data from {url}...")
try:
    df = pd.read_csv(url)
except Exception as e:
    print(f"Error downloading data: {e}")
    exit()

# Filter for cities with population > 1 million
# We assume the column containing population is named 'population' based on standard versions of this dataset
df_big = df[df['population'] > 1_000_000].copy()

print(f"Original rows: {len(df)}")
print(f"Filtered rows (>1M pop): {len(df_big)}")

if len(df_big) == 0:
    print("No cities found with > 1M population. Check column names or data source.")
    exit()

# Step 2: Compute Pairwise Haversine Distances

# The haversine_distances function expects data in RADIANS.
coords_rad = np.radians(df_big[['lat', 'lng']].to_numpy())

# Compute distance matrix (result is in radians)
dist_matrix_rad = haversine_distances(coords_rad)

# Convert to kilometers for context (Earth radius approx 6371 km)
earth_radius_km = 6371.0
dist_matrix_km = dist_matrix_rad * earth_radius_km

print(f"Computed pairwise distances. Matrix shape: {dist_matrix_km.shape}")

# Step 3: Clustering
n_clusters = 10
print(f"Clustering into {n_clusters} groups using AgglomerativeClustering...")

model = AgglomerativeClustering(
    n_clusters=n_clusters, 
    metric='precomputed', 
    linkage='average'
)

# Fit the model using the kilometer distance matrix
labels = model.fit_predict(dist_matrix_km)

# Add labels to dataframe
df_big['cluster'] = labels

# Visualization
print("Generating plot...")
plt.figure(figsize=(12, 8))

# Scatter plot: Longitude on X, Latitude on Y
scatter = plt.scatter(
    df_big['lng'], 
    df_big['lat'], 
    c=df_big['cluster'], 
    cmap='tab10', 
    s=25, 
    alpha=0.8,
    edgecolors='w',
    linewidth=0.5
)

plt.title(f'Clustering of World Cities (>1M Pop) into {n_clusters} Regions')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.colorbar(scatter, label='Cluster Label')
plt.grid(True, linestyle='--', alpha=0.3)

# Save plot
output_img = 'p4_clusters.png'
plt.savefig(output_img)
print(f"Plot saved to {output_img}")
plt.show()