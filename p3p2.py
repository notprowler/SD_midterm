import numpy as np
from sklearn.linear_model import LinearRegression

# Define the data
X = [3.3, 4.4, 5.5, 6.71, 6.93, 4.168, 9.779, 6.182, 7.59, 2.167,
     7.042, 10.791, 5.313, 7.997, 5.654, 9.27, 3.1]
Y = [1.7, 2.76, 2.09, 3.19, 1.694, 1.573, 3.366, 2.596, 2.53, 1.221,
     2.827, 3.465, 1.65, 2.904, 2.42, 2.94, 1.3]

# Reshape X for sklearn (needs 2D array: n_samples x n_features)
X_reshaped = np.array(X).reshape(-1, 1)
Y_array = np.array(Y)

# Part 1: Scikit-Learn Solution
print("--- Scikit-Learn Output ---")
model = LinearRegression()
model.fit(X_reshaped, Y_array)

print(f"Intercept: {model.intercept_}")
print(f"Slope: {model.coef_[0]}")


# Part 2: cuML Solution (Bonus)
print("\n--- cuML Output (Bonus) ---")
try:
    from cuml.linear_model import LinearRegression as cuLinearRegression
    
    cuml_model = cuLinearRegression()
    cuml_model.fit(X_reshaped, Y_array)
    
    print(f"Intercept: {cuml_model.intercept_}")
    print(f"Slope: {cuml_model.coef_[0]}")

except ImportError:
    print("cuML is not installed or not detected.")
except Exception as e:
    print(f"An error occurred while running cuML: {e}")