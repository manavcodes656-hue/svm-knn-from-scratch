
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_loader import load_digits_data
from src.preprocessing import (
    stratified_train_val_test_split,
    normalize_pixels,
)

df = load_digits_data()

X = df.drop(columns="digit").to_numpy(dtype=float)
y = df["digit"].to_numpy()

X_train, X_val, X_test, y_train, y_val, y_test = (
    stratified_train_val_test_split(X, y)
)

X_train = normalize_pixels(X_train)
X_val = normalize_pixels(X_val)
X_test = normalize_pixels(X_test)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Pixel range:", X_train.min(), "to", X_train.max())

print("\nClass distribution:")
print(dict(zip(*np.unique(y_train, return_counts=True))))

print("\nPreprocessing completed successfully.")
