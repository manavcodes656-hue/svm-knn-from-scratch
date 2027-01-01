
import numpy as np


def _validate_inputs(X, Z):
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)

    if X.ndim != 2 or Z.ndim != 2:
        raise ValueError("X and Z must be 2D arrays.")

    if X.shape[1] != Z.shape[1]:
        raise ValueError("X and Z must have the same number of features.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Z)):
        raise ValueError("Input data must contain only finite values.")

    return X, Z


def linear_kernel(X, Z):
    X, Z = _validate_inputs(X, Z)
    return np.dot(X, Z.T)


def polynomial_kernel(X, Z, degree=3, gamma=1.0, coef0=1.0):
    X, Z = _validate_inputs(X, Z)

    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
        raise ValueError("degree must be a positive integer.")

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite.")

    if not np.isfinite(coef0) or coef0 < 0:
        raise ValueError("coef0 must be non-negative and finite.")

    return (gamma * np.dot(X, Z.T) + coef0) ** degree


def rbf_kernel(X, Z, gamma=1.0):
    X, Z = _validate_inputs(X, Z)

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite.")

    X_squared = np.sum(X ** 2, axis=1).reshape(-1, 1)
    Z_squared = np.sum(Z ** 2, axis=1).reshape(1, -1)

    squared_distances = (
        X_squared + Z_squared - 2 * np.dot(X, Z.T)
    )

    squared_distances = np.maximum(squared_distances, 0)

    return np.exp(-gamma * squared_distances)
