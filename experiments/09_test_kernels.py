
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.kernels import (
    linear_kernel,
    polynomial_kernel,
    rbf_kernel
)


# Load Iris dataset
df = load_iris_data()

X = df.drop(columns=["species"]).to_numpy(dtype=float)
y = df["species"].to_numpy()

# Split and standardize dataset
X_train, X_test, y_train, y_test = train_test_split(X, y)

X_train, X_test = standardize(X_train, X_test)

# Select three standardized flower samples
X = X_train[:3]


# Calculate kernel matrices
linear_result = linear_kernel(X, X)
polynomial_result = polynomial_kernel(X, X)
rbf_result = rbf_kernel(X, X)


# Display results
print("LINEAR KERNEL:")
print(np.round(linear_result, 4))

print("\nPOLYNOMIAL KERNEL:")
print(np.round(polynomial_result, 4))

print("\nRBF KERNEL:")
print(np.round(rbf_result, 4))


# Validate kernel matrices
print("\nKERNEL VALIDATION:")

print("Linear shape:", linear_result.shape)
print("Polynomial shape:", polynomial_result.shape)
print("RBF shape:", rbf_result.shape)

print("RBF diagonal:", np.diag(rbf_result))
