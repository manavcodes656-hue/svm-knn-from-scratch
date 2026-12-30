import numpy as np

def linear_kernel(X, Z):
    return np.dot(X, Z.T)


def polynomial_kernel(X, Z, degree=3, gamma=1.0, coef0=1.0):
    return (gamma * np.dot(X, Z.T) + coef0) ** degree


def rbf_kernel(X, Z, gamma=1.0):
    X_squared = np.sum(X ** 2, axis=1).reshape(-1, 1)
    Z_squared = np.sum(Z ** 2, axis=1).reshape(1, -1)

    squared_distances = (
        X_squared + Z_squared - 2 * np.dot(X, Z.T)
    )

    squared_distances = np.maximum(squared_distances, 0)

    return np.exp(-gamma * squared_distances)
