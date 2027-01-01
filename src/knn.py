
import numpy as np
from collections import Counter


def euclidean_distance(point1, point2):
    """
    Calculate Euclidean distance between two points.
    """

    point1 = np.asarray(point1, dtype=float)
    point2 = np.asarray(point2, dtype=float)

    if point1.ndim != 1 or point2.ndim != 1:
        raise ValueError("Both points must be 1D arrays.")

    if point1.shape != point2.shape:
        raise ValueError("Both points must have the same dimensions.")

    if not np.all(np.isfinite(point1)) or not np.all(np.isfinite(point2)):
        raise ValueError("Points must contain finite values.")

    difference = point1 - point2

    return np.sqrt(np.sum(difference ** 2))


def manhattan_distance(point1, point2):
    """
    Calculate Manhattan distance between two points.
    """

    point1 = np.asarray(point1, dtype=float)
    point2 = np.asarray(point2, dtype=float)

    if point1.ndim != 1 or point2.ndim != 1:
        raise ValueError("Both points must be 1D arrays.")

    if point1.shape != point2.shape:
        raise ValueError("Both points must have the same dimensions.")

    if not np.all(np.isfinite(point1)) or not np.all(np.isfinite(point2)):
        raise ValueError("Points must contain finite values.")

    return np.sum(np.abs(point1 - point2))


def get_nearest_neighbors(X_train, query_point, k, distance_metric):
    """
    Find the indices of the K nearest training samples.
    """

    X_train = np.asarray(X_train, dtype=float)
    query_point = np.asarray(query_point, dtype=float)

    if X_train.ndim != 2:
        raise ValueError("X_train must be a 2D array.")

    if len(X_train) == 0:
        raise ValueError("Training data cannot be empty.")

    if query_point.ndim != 1:
        raise ValueError("Query point must be a 1D array.")

    if X_train.shape[1] != len(query_point):
        raise ValueError("Query point feature count does not match training data.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        raise ValueError("k must be an integer.")

    if k < 1 or k > len(X_train):
        raise ValueError("Invalid value of k.")

    if not callable(distance_metric):
        raise ValueError("Distance metric must be callable.")

    if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(query_point)):
        raise ValueError("Input data must contain finite values.")

    distances = []

    for index, training_point in enumerate(X_train):

        distance = distance_metric(query_point, training_point)

        if not np.isfinite(distance) or distance < 0:
            raise ValueError("Distance metric returned an invalid distance.")

        distances.append((distance, index))

    distances.sort(key=lambda item: (item[0], item[1]))

    return distances[:k]


def majority_vote(neighbors, y_train):
    """
    Predict the class using majority voting.

    In case of a tie, the class whose nearest occurrence
    appears first among the neighbors is selected.
    """

    y_train = np.asarray(y_train)

    if len(neighbors) == 0:
        raise ValueError("At least one neighbor is required.")

    neighbor_labels = []

    for distance, index in neighbors:

        if not isinstance(index, (int, np.integer)):
            raise ValueError("Neighbor index must be an integer.")

        if index < 0 or index >= len(y_train):
            raise ValueError("Neighbor index is out of range.")

        neighbor_labels.append(y_train[index])

    votes = Counter(neighbor_labels)

    max_votes = max(votes.values())

    # Resolve ties using the closest neighbor's class.
    for label in neighbor_labels:
        if votes[label] == max_votes:
            return label


class KNNClassifier:

    def __init__(self, k=5, distance_metric=euclidean_distance):

        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise ValueError("k must be an integer.")

        if k < 1:
            raise ValueError("k must be at least 1.")

        if not callable(distance_metric):
            raise ValueError("Distance metric must be callable.")

        self.k = k
        self.distance_metric = distance_metric

        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        Store training observations and labels.
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array.")

        if len(X) == 0:
            raise ValueError("Training data cannot be empty.")

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        if self.k > len(X):
            raise ValueError("k cannot exceed the number of training samples.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values.")

        if pd_is_missing(y):
            raise ValueError("Target labels cannot contain missing values.")

        self.X_train = X.copy()
        self.y_train = y.copy()

        return self

    def predict(self, X):
        """
        Predict class labels for input observations.
        """

        if self.X_train is None:
            raise ValueError("Model must be fitted before prediction.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Input feature count does not match training data.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values.")

        predictions = []

        for query_point in X:

            neighbors = get_nearest_neighbors(
                self.X_train,
                query_point,
                self.k,
                self.distance_metric
            )

            prediction = majority_vote(
                neighbors,
                self.y_train
            )

            predictions.append(prediction)

        return np.asarray(predictions)


def pd_is_missing(values):
    """
    Check missing target values without requiring pandas.
    """

    try:
        return bool(np.any(np.asarray(values, dtype=float) != np.asarray(values, dtype=float)))
    except (TypeError, ValueError):
        return any(
            value is None
            or (
                isinstance(value, (float, np.floating))
                and np.isnan(value)
            )
            for value in values
        )
