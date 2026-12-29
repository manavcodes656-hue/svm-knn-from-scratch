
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

