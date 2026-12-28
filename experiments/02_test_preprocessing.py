import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize

df = load_iris_data()

# Separate features (X) and labels (y)
X = df.drop(columns=["species"]).to_numpy(dtype=float)
y = df["species"].to_numpy()


X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train_scaled, X_test_scaled = standardize(X_train, X_test)


print("ORIGINAL DATASET:", X.shape)
print("TRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

print("\nTRAINING FEATURE MEANS:")
print(np.round(X_train_scaled.mean(axis=0), 4))

print("\nTRAINING FEATURE STANDARD DEVIATIONS:")
print(np.round(X_train_scaled.std(axis=0), 4))

print("\nFIRST SCALED TEST SAMPLE:")
print(np.round(X_test_scaled[0], 4))