
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.knn import KNNClassifier, euclidean_distance


# Load dataset
df = load_iris_data()

X = df.drop(columns=["species"]).to_numpy(dtype=float)
y = df["species"].to_numpy()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Standardize
X_train, X_test = standardize(X_train, X_test)

# Create classifier
model = KNNClassifier(k=5, distance_metric=euclidean_distance)

# Train classifier
model.fit(X_train, y_train)

# Predict test samples
predictions = model.predict(X_test)

# Display results
print("TOTAL TEST SAMPLES:", len(y_test))
print("TOTAL PREDICTIONS:", len(predictions))

print("\nFIRST 10 PREDICTIONS:")

for i in range(10):
    print(
        f"Actual: {y_test[i]} | "
        f"Predicted: {predictions[i]} | "
        f"Correct: {y_test[i] == predictions[i]}"
    )

accuracy = np.mean(predictions == y_test) * 100
print("\nMODEL ACCURACY:", round(accuracy, 2), "%")