
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.svm import LinearSVM


# Load Iris dataset
df = load_iris_data()

# Select two species for binary classification
df = df[df["species"].isin([
    "Iris-setosa",
    "Iris-versicolor"
])]

X = df.drop(columns=["species"]).to_numpy(dtype=float)

# Convert species into binary labels
y = np.where(
    df["species"].to_numpy() == "Iris-setosa",
    -1,
    1
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Standardize features
X_train, X_test = standardize(X_train, X_test)


# Create and train SVM
model = LinearSVM(
    learning_rate=0.001,
    lambda_param=0.01,
    epochs=1000
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = np.mean(predictions == y_test) * 100


# Display results
print("TRAINING SAMPLES:", len(X_train))
print("TESTING SAMPLES:", len(X_test))

print("\nLEARNED WEIGHTS:")
print(model.weights)

print("\nLEARNED BIAS:")
print(model.bias)

print("\nFIRST 10 PREDICTIONS:")

for i in range(min(10, len(y_test))):
    print(
        f"Actual: {y_test[i]:2.0f} | "
        f"Predicted: {predictions[i]:2.0f} | "
        f"Correct: {predictions[i] == y_test[i]}"
    )

print("\nLINEAR SVM ACCURACY:", round(accuracy, 2), "%")
