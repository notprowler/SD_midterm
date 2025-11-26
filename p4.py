import matplotlib
# Fix 1: Set backend to 'Agg' to avoid "Unable to init server" errors on headless servers
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import haversine_distances
from sklearn.cluster import AgglomerativeClustering
from math import radians

# ---------------------------------------------------------
# Step 1: Load and Filter Data
# ---------------------------------------------------------
# We list possible URLs because the exact filename in the Gist might vary.
# We target 'worldcities.csv' specifically to avoid downloading the README.md.
base_gist_url = "https://gist.githubusercontent.com/jlewis8756/6b83a54351e91012b9fd541356a347c9/raw"
possible_filenames = ["worldcities.csv", "cities.csv", "world_cities.csv"]

df = None
for fname in possible_filenames:
    url = f"{base_gist_url}/{fname}"
    print(f"Attempting to download data from: {url}")
    try:
        # Try reading the CSV
        temp_df = pd.read_csv(url)
        
        # Check if it looks like a valid CSV (has more than 1 column)
        if len(temp_df.columns) > 1:
            df = temp_df
            print("Successfully loaded data.")
            break
        else:
            print("File loaded but looks like text/readme (only 1 column). Trying next...")
    except Exception as e:
        print(f"Failed to load {fname}: {e}")

if df is None:
    print("Error: Could not load a valid CSV file from any of the expected URLs.")
    exit()

# Fix 2: Sanitize column names (remove spaces and convert to lowercase)
df.columns = df.columns.str.strip().str.lower()
print(f"Columns found: {df.columns.tolist()}")

# Identify the population column (handle common variations)
pop_col = 'population'
if 'population' not in df.columns:
    if 'pop' in df.columns:
        pop_col = 'pop'
    elif 'population_proper' in df.columns: # Common in some versions
        pop_col = 'population_proper'
    else:
        print("Error: Could not find a 'population' column.")
        print(f"Available columns: {df.columns.tolist()}")
        exit()

print(f"Using '{pop_col}' as the population column.")

# Filter for cities with population > 1 million
df_big = df[df[pop_col] > 1_000_000].copy()

print(f"Original rows: {len(df)}")
print(f"Filtered rows (>1M pop): {len(df_big)}")

if len(df_big) == 0:
    print("No cities found with > 1M population. Check data source.")
    exit()

# ---------------------------------------------------------
# Step 2: Compute Pairwise Haversine Distances
# ---------------------------------------------------------
# The haversine_distances function expects data in RADIANS.
# It also expects the format [latitude, longitude].
coords_rad = np.radians(df_big[['lat', 'lng']].to_numpy())

# Compute distance matrix (result is in radians)
dist_matrix_rad = haversine_distances(coords_rad)

# Convert to kilometers for context (Earth radius approx 6371 km)
earth_radius_km = 6371.0
dist_matrix_km = dist_matrix_rad * earth_radius_km

print(f"Computed pairwise distances. Matrix shape: {dist_matrix_km.shape}")

# ---------------------------------------------------------
# Step 3: Clustering
# ---------------------------------------------------------
# We will use AgglomerativeClustering with precomputed distances.
# Parameters: n_clusters=10 (to separate major world regions), linkage='average'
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

# ---------------------------------------------------------
# Visualization
# ---------------------------------------------------------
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
# Note: plt.show() is removed because we are in a headless environment
