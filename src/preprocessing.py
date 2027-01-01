
import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Split features and labels into training and testing datasets.
    """

    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")

    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples.")

    if len(X) < 2:
        raise ValueError("At least two samples are required.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values.")

    test_count = int(len(X) * test_size)

    if test_count < 1 or test_count >= len(X):
        raise ValueError(
            "test_size must produce at least one training and one testing sample."
        )

    rng = np.random.default_rng(random_state)

    indices = rng.permutation(len(X))

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    return (
        X[train_indices],
        X[test_indices],
        y[train_indices],
        y[test_indices]
    )


def standardize(X_train, X_test):
    """
    Standardize training and testing data using training statistics.
    """

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Training and testing data must be 2D arrays.")

    if len(X_train) == 0:
        raise ValueError("Training data cannot be empty.")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            "Training and testing data must have the same feature count."
        )

    if not np.all(np.isfinite(X_train)):
        raise ValueError("Training data contains non-finite values.")

    if not np.all(np.isfinite(X_test)):
        raise ValueError("Testing data contains non-finite values.")

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled
