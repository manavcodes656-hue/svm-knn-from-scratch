
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.knn import euclidean_distance, get_nearest_neighbors, majority_vote


df = load_iris_data()

X = df.drop(columns=["species"]).to_numpy(dtype=float)
y = df["species"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train, X_test = standardize(X_train, X_test)

query_point = X_test[0]

neighbors = get_nearest_neighbors(
    X_train,
    query_point,
    k=5,
    distance_metric=euclidean_distance
)

prediction = majority_vote(neighbors, y_train)
print("PREDICTED SPECIES:", prediction)
print("ACTUAL SPECIES:", y_test[0])
print("CORRECT PREDICTION:", prediction == y_test[0])
