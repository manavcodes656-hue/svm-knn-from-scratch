
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.knn import euclidean_distance, get_nearest_neighbors


# Load the dataset
df = load_iris_data()

X = df.drop(columns=["species"]).to_numpy(dtype=float)
y = df["species"].to_numpy()

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Standardize features
X_train, X_test = standardize(X_train, X_test)

# Select the first test flower
query_point = X_test[0]

# Find its 5 nearest neighbours
neighbors = get_nearest_neighbors(
    X_train,
    query_point,
    k=5,
    distance_metric=euclidean_distance
)

print("QUERY FLOWER:", query_point)
print("\n5 NEAREST NEIGHBOURS:")

for distance, index in neighbors:
    print(
        f"Distance: {distance:.4f} | "
        f"Species: {y_train[index]}"
    )
