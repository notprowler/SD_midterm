import time
import math
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

# Check for Numba/CUDA availability
try:
    from numba import cuda
    import numba
    HAS_CUDA = cuda.is_available()
except ImportError:
    HAS_CUDA = False
    print("Warning: Numba not found or CUDA not available. GPU part will be skipped.")

# ---------------------------------------------------------
# Part 1: Data Loading (Same as p4.py)
# ---------------------------------------------------------
base_gist_url = "https://gist.githubusercontent.com/jlewis8756/6b83a54351e91012b9fd541356a347c9/raw"
possible_filenames = ["worldcities.csv", "cities.csv", "world_cities.csv"]

df = None
for fname in possible_filenames:
    url = f"{base_gist_url}/{fname}"
    try:
        temp_df = pd.read_csv(url)
        if len(temp_df.columns) > 1:
            df = temp_df
            break
    except:
        continue

if df is None:
    print("Error: Could not load data.")
    exit()

# Sanitize columns
df.columns = df.columns.str.strip().str.lower()
pop_col = 'population'
if 'population' not in df.columns:
    pop_col = 'pop' if 'pop' in df.columns else 'population_proper'

# Filter (>1M population)
df_big = df[df[pop_col] > 1_000_000].copy()
coords = np.radians(df_big[['lat', 'lng']].to_numpy())
n_cities = len(coords)
print(f"Dataset loaded: {n_cities} cities with >1M population.")

# ---------------------------------------------------------
# Implementation 1: Pure Python
# ---------------------------------------------------------
def haversine_pure_python(coords):
    n = len(coords)
    # Initialize result matrix
    dists = [[0.0] * n for _ in range(n)]
    
    # Nested loops (Inefficient in Python, good for baseline comparison)
    for i in range(n):
        for j in range(n):
            lat1, lon1 = coords[i]
            lat2, lon2 = coords[j]
            
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            
            a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
            
            dists[i][j] = c * 6371.0 # Earth radius
            
    return dists

# ---------------------------------------------------------
# Implementation 2: CUDA Kernel (Numba)
# ---------------------------------------------------------
if HAS_CUDA:
    @cuda.jit
    def haversine_kernel(coords, out_matrix):
        # 2D Grid logic
        i, j = cuda.grid(2)
        
        n_rows = out_matrix.shape[0]
        n_cols = out_matrix.shape[1]
        
        if i < n_rows and j < n_cols:
            lat1 = coords[i, 0]
            lon1 = coords[i, 1]
            lat2 = coords[j, 0]
            lon2 = coords[j, 1]
            
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            
            # Haversine Formula
            a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
            
            out_matrix[i, j] = c * 6371.0

# ---------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------
print("\nStarting Benchmarks...\n")

# --- 1. Pure Python ---
print("Running Pure Python implementation...")
start = time.time()
python_res = haversine_pure_python(coords.tolist()) # Pass list for pure python speed
python_time = (time.time() - start) * 1000
print(f"Pure Python Time: {python_time:.2f} ms")

# --- 2. Scikit-Learn ---
print("Running Scikit-Learn implementation...")
start = time.time()
sklearn_res = haversine_distances(coords) * 6371.0
sklearn_time = (time.time() - start) * 1000
print(f"Scikit-Learn Time: {sklearn_time:.2f} ms")

# --- 3. CUDA (Numba) ---
cuda_time = 0.0
if HAS_CUDA:
    print("Running CUDA implementation...")
    
    # Configuration
    threadsperblock = (16, 16)
    blockspergrid_x = math.ceil(n_cities / threadsperblock[0])
    blockspergrid_y = math.ceil(n_cities / threadsperblock[1])
    blockspergrid = (blockspergrid_x, blockspergrid_y)
    
    # Memory transfer + Execution
    start = time.time()
    
    # Move data to device
    d_coords = cuda.to_device(coords)
    d_out = cuda.device_array((n_cities, n_cities), dtype=np.float32)
    
    # Launch Kernel
    haversine_kernel[blockspergrid, threadsperblock](d_coords, d_out)
    
    # Wait for GPU to finish
    cuda.synchronize()
    
    # Copy back
    cuda_res = d_out.copy_to_host()
    
    cuda_time = (time.time() - start) * 1000
    print(f"CUDA Time (incl. transfer): {cuda_time:.2f} ms")
else:
    print("CUDA Time: N/A (GPU not available)")

# ---------------------------------------------------------
# Final Report
# ---------------------------------------------------------
print("\n" + "="*50)
print(f"      PERFORMANCE COMPARISON (N={n_cities} cities)")
print("="*50)
print(f"{'Method':<20} | {'Time (ms)':<15} | {'Speedup (vs Python)':<15}")
print("-" * 55)

print(f"{'Pure Python':<20} | {python_time:<15.2f} | {'1.0x':<15}")

speedup_sklearn = python_time / sklearn_time if sklearn_time > 0 else 0
print(f"{'Scikit-Learn':<20} | {sklearn_time:<15.2f} | {f'{speedup_sklearn:.1f}x':<15}")

if HAS_CUDA:
    speedup_cuda = python_time / cuda_time if cuda_time > 0 else 0
    print(f"{'CUDA (Numba)':<20} | {cuda_time:<15.2f} | {f'{speedup_cuda:.1f}x':<15}")
else:
    print(f"{'CUDA (Numba)':<20} | {'N/A':<15} | {'-':<15}")
