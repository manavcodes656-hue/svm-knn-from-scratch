
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_loader import load_digits_data
from src.preprocessing import (
    stratified_train_val_test_split,
    normalize_pixels,
)
from src.knn import KNNClassifier, euclidean_distance, manhattan_distance


df = load_digits_data()

X = df.drop(columns="digit").to_numpy(dtype=float)
y = df["digit"].to_numpy()

X_train, X_val, X_test, y_train, y_val, y_test = (
    stratified_train_val_test_split(X, y)
)

X_train = normalize_pixels(X_train)
X_val = normalize_pixels(X_val)
X_test = normalize_pixels(X_test)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred) * 100


results = []

for metric_name, metric in [
    ("Euclidean", euclidean_distance),
    ("Manhattan", manhattan_distance),
]:

    print(f"\n{metric_name} Distance")

    for k in range(1, 16):
        model = KNNClassifier(k=k, distance_metric=metric)
        model.fit(X_train, y_train)

        predictions = model.predict(X_val)
        score = accuracy(y_val, predictions)

        results.append((metric_name, k, score))
        print(f"k={k:2d} | Validation Accuracy: {score:.2f}%")


results_df = pd.DataFrame(
    results, columns=["Distance", "K", "Validation Accuracy"]
)

best_result = results_df.loc[
    results_df["Validation Accuracy"].idxmax()
]

best_metric = (
    euclidean_distance
    if best_result["Distance"] == "Euclidean"
    else manhattan_distance
)

best_k = int(best_result["K"])

print("\nBest Configuration")
print(best_result)

final_model = KNNClassifier(k=best_k, distance_metric=best_metric)
final_model.fit(X_train, y_train)

test_predictions = final_model.predict(X_test)

print("\nFinal Test Accuracy:", f"{accuracy(y_test, test_predictions):.2f}%")
