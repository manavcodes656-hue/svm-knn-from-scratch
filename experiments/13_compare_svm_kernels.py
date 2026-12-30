import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.kernel_svm import KernelSVM
from src.kernels import (
    linear_kernel,
    polynomial_kernel,
    rbf_kernel
)


# Load and prepare the Iris dataset.
df = load_iris_data()

df = df[df["species"].isin([
    "Iris-setosa",
    "Iris-versicolor"
])]

X = df.drop(columns=["species"]).to_numpy(dtype=float)

y = np.where(
    df["species"].to_numpy() == "Iris-setosa",
    -1,
    1
)

# Use the same split for all kernels.
X_train, X_test, y_train, y_test = train_test_split(X, y)

X_train, X_test = standardize(X_train, X_test)


# Define the kernels.
kernels = {
    "Linear": linear_kernel,
    "Polynomial": polynomial_kernel,
    "RBF": rbf_kernel
}

results = []


# Train and evaluate each kernel.
for kernel_name, kernel_function in kernels.items():

    model = KernelSVM(
        C=1.0,
        kernel=kernel_function,
        max_passes=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = np.mean(predictions == y_test) * 100

    support_vectors = len(model.support_vector_indices)

    results.append({
        "Kernel": kernel_name,
        "Accuracy": accuracy,
        "Support Vectors": support_vectors
    })


# Display results.
print("\nSVM KERNEL COMPARISON")
print("-" * 55)

for result in results:
    print(
        f"{result['Kernel']:12} | "
        f"Accuracy: {result['Accuracy']:6.2f}% | "
        f"Support Vectors: {result['Support Vectors']}"
    )

print("-" * 55)

best_model = max(results, key=lambda item: item["Accuracy"])

print("\nBEST PERFORMING KERNEL:", best_model["Kernel"])
print("BEST ACCURACY:", round(best_model["Accuracy"], 2), "%")
