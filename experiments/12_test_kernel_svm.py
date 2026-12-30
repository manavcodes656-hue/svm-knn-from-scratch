import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.kernel_svm import KernelSVM


df = load_iris_data()

# Start with binary classification.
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

X_train, X_test, y_train, y_test = train_test_split(X, y)

X_train, X_test = standardize(X_train, X_test)

model = KernelSVM(
    C=1.0,
    max_passes=10,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = np.mean(predictions == y_test) * 100

print("TRAINING SAMPLES:", len(X_train))
print("TESTING SAMPLES:", len(X_test))

print("\nSUPPORT VECTORS:", len(model.support_vector_indices))

print("LEARNED BIAS:", round(model.bias, 4))

print("\nFIRST 10 PREDICTIONS:")

for i in range(min(10, len(y_test))):
    print(
        f"Actual: {y_test[i]:2.0f} | "
        f"Predicted: {predictions[i]:2.0f} | "
        f"Correct: {predictions[i] == y_test[i]}"
    )

print("\nKERNEL SVM ACCURACY:", round(accuracy, 2), "%")
print("\nOPTIMIZATION VALIDATION:")

print(
    "Sum of alpha * y:",
    round(np.sum(model.alphas * y_train), 8)
)

print(
    "Minimum alpha:",
    round(np.min(model.alphas), 8)
)

print(
    "Maximum alpha:",
    round(np.max(model.alphas), 8)
)

print(
    "Dual constraint satisfied:",
    abs(np.sum(model.alphas * y_train)) < 1e-6
)

print(
    "Alpha bounds satisfied:",
    np.all(model.alphas >= -1e-8)
    and np.all(model.alphas <= model.C + 1e-8)
)
