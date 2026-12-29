
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.knn import KNNClassifier, euclidean_distance


df = load_iris_data()

X = df.drop(columns=["species"]).to_numpy(dtype=float)
y = df["species"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train, X_test = standardize(X_train, X_test)


k_values = range(1, 21)
accuracies = []
errors = []

print("K VALUE | ACCURACY | ERROR")
print("-" * 35)

for k in k_values:

    model = KNNClassifier(
        k=k,
        distance_metric=euclidean_distance
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = np.mean(predictions == y_test) * 100
    error = 100 - accuracy

    accuracies.append(accuracy)
    errors.append(error)

    print(f"{k:7} | {accuracy:7.2f}% | {error:.2f}%")


# Plot error against K
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    errors,
    marker="o"
)

plt.title("Elbow Method for KNN")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Classification Error (%)")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(
    PROJECT_ROOT / "results" / "knn_elbow.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
