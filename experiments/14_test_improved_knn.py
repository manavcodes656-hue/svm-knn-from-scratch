
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.knn import (
    euclidean_distance,
    manhattan_distance,
    get_nearest_neighbors,
    majority_vote,
    KNNClassifier
)

# Test distance calculations
point1 = np.array([1, 2])
point2 = np.array([4, 6])

print("Euclidean Distance:", euclidean_distance(point1, point2))
print("Manhattan Distance:", manhattan_distance(point1, point2))

# Test nearest neighbors
X_train = np.array([
    [1, 1],
    [2, 2],
    [5, 5],
    [8, 8]
])

y_train = np.array(["A", "A", "B", "B"])

query = np.array([1.5, 1.5])

neighbors = get_nearest_neighbors(
    X_train,
    query,
    3,
    euclidean_distance
)

print("\nNearest Neighbors:", neighbors)

# Test majority voting
prediction = majority_vote(neighbors, y_train)

print("Majority Vote Prediction:", prediction)

# Test classifier
model = KNNClassifier(k=3)

model.fit(X_train, y_train)

predictions = model.predict(
    np.array([
        [1.5, 1.5],
        [7, 7]
    ])
)

print("\nClassifier Predictions:", predictions)

# Test validation
try:
    KNNClassifier(k=0)
except ValueError as error:
    print("\nValidation Test Passed:", error)
