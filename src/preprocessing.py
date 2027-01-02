
import numpy as np


def _validate_split(X, y, test_size):
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or X.size == 0 or y.shape != (len(X),):
        raise ValueError("Provide a nonempty 2D array and one label per sample.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not np.all(np.isfinite(X)):
        raise ValueError("Features must be finite.")
    return X, y


def train_test_split(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""

    X, y = _validate_split(X, y, test_size)
    test_count = int(len(X) * test_size)
    if test_count == 0:
        raise ValueError("test_size must yield at least one test sample.")

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X))

    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_split(X, y, test_size=0.2, random_state=42):
    """Split data while keeping class proportions similar."""

    X, y = _validate_split(X, y, test_size)
    rng = np.random.default_rng(random_state)
    train_idx, test_idx = [], []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        if len(indices) < 2:
            raise ValueError("Each class needs at least two samples for this split.")
        rng.shuffle(indices)

        # Keep at least one example of each class in both sets.
        test_count = min(len(indices) - 1, max(1, round(len(indices) * test_size)))

        test_idx.extend(indices[:test_count])
        train_idx.extend(indices[test_count:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_train_val_test_split(X, y, random_state=42):
    """Split data into 70% training, 15% validation and 15% testing."""

    X_train, X_temp, y_train, y_temp = stratified_split(
        X, y, test_size=0.30, random_state=random_state
    )

    X_val, X_test, y_val, y_test = stratified_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state + 1
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def standardize(X_train, X_test):
    """Standardize data using training-set statistics."""

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    if X_train.ndim != 2 or X_train.size == 0:
        raise ValueError("Training data must be a nonempty 2D array.")
    if X_test.ndim != 2 or X_test.shape[1] != X_train.shape[1]:
        raise ValueError("Test data must be 2D and match the training features.")
    if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(X_test)):
        raise ValueError("Features must be finite.")

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1

    return (X_train - mean) / std, (X_test - mean) / std


def normalize_pixels(X):
    """Scale Digits pixel values from 0-16 to 0-1."""

    return np.asarray(X, dtype=float) / 16.0
