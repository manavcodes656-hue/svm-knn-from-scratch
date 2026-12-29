
import numpy as np


def euclidean_distance(point1, point2):
    """
    Calculate Euclidean distance between two points.
    """
    difference = point1 - point2
    squared_difference = difference ** 2

    return np.sqrt(np.sum(squared_difference))


def manhattan_distance(point1, point2):
   
    difference = np.abs(point1 - point2)

    return np.sum(difference)


def get_nearest_neighbors(X_train, query_point, k, distance_metric):
    """
    Find the indices of the K nearest training samples.
    """
    distances = []

    for index, training_point in enumerate(X_train):
        distance = distance_metric(query_point, training_point)
        distances.append((distance, index))

    distances.sort(key=lambda item: item[0])
    nearest_neighbors = distances[:k]
    return nearest_neighbors


from collections import Counter


def majority_vote(neighbors, y_train):
    """
    Predict the class using majority voting.
    """
    neighbor_labels = []

    for distance, index in neighbors:
        neighbor_labels.append(y_train[index])

    votes = Counter(neighbor_labels)

    predicted_class = votes.most_common(1)[0][0]

    return predicted_class



class KNNClassifier:

    def __init__(self, k=5, distance_metric=euclidean_distance):
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")

        if self.k < 1 or self.k > len(X):
            raise ValueError("Invalid value of k.")

        self.X_train = X
        self.y_train = y

        return self

    def predict(self, X):
        if self.X_train is None:
            raise ValueError("Model must be fitted before prediction.")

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

        return np.array(predictions)
