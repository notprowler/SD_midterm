import pandas as pd

data = {
    'kind': ['cat', 'dog', 'cat', 'dog'],
    'height': [9.1, 6.0, 9.5, 34.0],
    'weight': [7.9, 7.5, 9.9, 198.0]
}

# Part 1: Pandas Solution
print("--- Pandas Output ---")
df = pd.DataFrame(data)

# Group by 'kind', select 'height', and calculate min and max
result = df.groupby('kind')['height'].agg(['min', 'max'])
print(result)


# Part 2: cuDF Solution (Bonus)
print("\n--- cuDF Output (Bonus) ---")
try:
    import cudf
    
    # Create cuDF DataFrame
    gdf = cudf.DataFrame(data)
    
    # Group by 'kind', select 'height', and calculate min and max
    cudf_result = gdf.groupby('kind')['height'].agg(['min', 'max'])
    print(cudf_result)

except ImportError:
    print("cuDF is not installed or not detected.")