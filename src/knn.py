
import numpy as np
from collections import Counter


def _point_difference(a, b):
    # Convert before subtraction so unsigned pixel values cannot wrap around.
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Points must be 1D with the same number of features.")
    return a - b


def euclidean_distance(a, b):
    return np.sqrt(np.sum(_point_difference(a, b) ** 2))


def manhattan_distance(a, b):
    return np.sum(np.abs(_point_difference(a, b)))


def _validate_k(k):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer.")


def get_nearest_neighbors(X_train, query, k, distance_metric):
    _validate_k(k)
    X_train = np.asarray(X_train, dtype=float)
    query = np.asarray(query, dtype=float)
    if X_train.ndim != 2 or query.shape != (X_train.shape[1],):
        raise ValueError("Query must be a 1D point matching the training features.")
    if k > len(X_train):
        raise ValueError("k cannot exceed the number of training samples.")

    if distance_metric == euclidean_distance:
        distances = np.sqrt(np.sum((X_train - query) ** 2, axis=1))
    elif distance_metric == manhattan_distance:
        distances = np.sum(np.abs(X_train - query), axis=1)
    else:
        distances = np.array([
            distance_metric(query, point) for point in X_train
        ])

    if not np.all(np.isfinite(distances)):
        raise ValueError("Distances must be finite.")
    indices = np.argsort(distances)[:k]
    return [(distances[i], i) for i in indices]


def majority_vote(neighbors, y_train):
    labels = [y_train[index] for _, index in neighbors]
    counts = Counter(labels)

    # In a tie, choose the label of the nearest neighbor.
    return max(counts, key=lambda label: (counts[label], -labels.index(label)))


class KNNClassifier:

    def __init__(self, k=5, distance_metric=euclidean_distance):
        _validate_k(k)
        if not callable(distance_metric):
            raise ValueError("Distance metric must be callable.")
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or X.size == 0 or y.shape != (len(X),):
            raise ValueError("Provide a nonempty 2D array and one label per sample.")
        if self.k > len(X):
            raise ValueError("k cannot exceed the number of training samples.")
        if not np.all(np.isfinite(X)):
            raise ValueError("Training features must be finite.")

        self.X_train = X
        self.y_train = y
        return self

    def predict(self, X):
        if self.X_train is None:
            raise ValueError("Train the model before making predictions.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("X must be 2D with the same features as training data.")
        if not np.all(np.isfinite(X)):
            raise ValueError("Prediction features must be finite.")

        predictions = []

        for query in X:
            neighbors = get_nearest_neighbors(
                self.X_train, query, self.k, self.distance_metric
            )
            predictions.append(majority_vote(neighbors, self.y_train))

        return np.asarray(predictions)
