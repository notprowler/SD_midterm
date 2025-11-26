import pandas as pd
import time
import os
import glob

# Define the directory and search for a parquet file
data_dir = '/tmp/tlcdata/'
parquet_files = glob.glob(os.path.join(data_dir, '*.parquet'))

if not parquet_files:
    print(f"Warning: No .parquet files found in {data_dir}")
    print("Please ensure you are running this on the GPU server with the data present.")
    parquet_filename = 'yellow_tripdata_2009-01.parquet'
else:
    parquet_filename = parquet_files[0]

csv_filename = 'temp_tripdata.csv'

print(f"Processing file: {parquet_filename}...\n")

# 1. Measure Parquet Read Time
if os.path.exists(parquet_filename):
    start_time = time.time()
    df = pd.read_parquet(parquet_filename)
    end_time = time.time()
    parquet_read_time_ms = (end_time - start_time) * 1000
    
    # Get Parquet file size
    parquet_size_bytes = os.path.getsize(parquet_filename)
    
    print(f"Parquet Read Time: {parquet_read_time_ms:.2f} ms")
    print(f"Parquet File Size: {parquet_size_bytes / (1024*1024):.2f} MB")

    # 2. Convert to CSV
    print("\nConverting to CSV (this may take a moment)...")
    df.to_csv(csv_filename, index=False)
    
    # Get CSV file size
    csv_size_bytes = os.path.getsize(csv_filename)
    print(f"CSV File Size:     {csv_size_bytes / (1024*1024):.2f} MB")

    # 3. Measure CSV Read Time
    print("Reading back from CSV...")
    start_time = time.time()
    df_csv = pd.read_csv(csv_filename)
    end_time = time.time()
    csv_read_time_ms = (end_time - start_time) * 1000

    print(f"CSV Read Time:     {csv_read_time_ms:.2f} ms")

    # 4. Final Comparison Report
    print("\n" + "="*40)
    print("           PERFORMANCE REPORT           ")
    print("="*40)
    print(f"{'Metric':<20} | {'Parquet':<10} | {'CSV':<10}")
    print("-" * 46)
    print(f"{'File Size (MB)':<20} | {parquet_size_bytes/(1024*1024):<10.2f} | {csv_size_bytes/(1024*1024):<10.2f}")
    print(f"{'Read Time (ms)':<20} | {parquet_read_time_ms:<10.2f} | {csv_read_time_ms:<10.2f}")

else:
    print(f"Error: The file '{parquet_filename}' does not exist.")