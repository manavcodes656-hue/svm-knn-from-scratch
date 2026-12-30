
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.knn import KNNClassifier, euclidean_distance, manhattan_distance


# Load dataset
df = load_iris_data()

X = df.drop(columns=["species"]).to_numpy(dtype=float)
y = df["species"].to_numpy()

# Split and standardize
X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train, X_test = standardize(X_train, X_test)


# Compare distance metrics
distance_metrics = {
    "Euclidean": euclidean_distance,
    "Manhattan": manhattan_distance
}

k_values = range(1, 21)

results = {}

for metric_name, metric_function in distance_metrics.items():

    accuracies = []

    for k in k_values:

        model = KNNClassifier(
            k=k,
            distance_metric=metric_function
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = np.mean(predictions == y_test) * 100

        accuracies.append(accuracy)

    results[metric_name] = accuracies


# Display comparison
print("K | EUCLIDEAN | MANHATTAN")
print("-" * 35)

for i, k in enumerate(k_values):
    print(
        f"{k:2} | "
        f"{results['Euclidean'][i]:8.2f}% | "
        f"{results['Manhattan'][i]:8.2f}%"
    )


# Plot comparison
plt.figure(figsize=(10, 6))

for metric_name, accuracies in results.items():
    plt.plot(
        list(k_values),
        accuracies,
        marker="o",
        label=metric_name
    )

plt.title("Euclidean vs Manhattan Distance")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Classification Accuracy (%)")
plt.xticks(list(k_values))
plt.legend()
plt.grid(True)

plt.savefig(
    PROJECT_ROOT / "results" / "distance_metric_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
