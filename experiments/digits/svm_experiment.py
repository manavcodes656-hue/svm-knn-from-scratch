
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_loader import load_digits_data
from src.preprocessing import (
    stratified_train_val_test_split,
    normalize_pixels,
)
from src.kernels import (
    linear_kernel,
    polynomial_kernel,
    rbf_kernel,
)
from src.one_vs_rest import OneVsRestSVM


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


kernels = {
    "Linear": linear_kernel,
    "Polynomial": lambda X, Z: polynomial_kernel(
        X, Z, degree=3, gamma=1/64, coef0=1
    ),
    "RBF": lambda X, Z: rbf_kernel(X, Z, gamma=1/64),
}

results = []
trained_models = {}

for name, kernel in kernels.items():

    print(f"\nTraining {name} SVM...")

    start = time.time()

    model = OneVsRestSVM(kernel=kernel, C=1.0)
    model.fit(X_train, y_train)

    training_time = time.time() - start

    predictions = model.predict(X_val)
    score = accuracy(y_val, predictions)

    trained_models[name] = model

    results.append({
        "Kernel": name,
        "Validation Accuracy": score,
        "Training Time": training_time,
    })

    print(f"Validation Accuracy: {score:.2f}%")
    print(f"Training Time: {training_time:.2f} seconds")


results_df = pd.DataFrame(results)

print("\nKERNEL COMPARISON")
print(results_df.to_string(index=False))

best_name = results_df.loc[
    results_df["Validation Accuracy"].idxmax(),
    "Kernel"
]

best_model = trained_models[best_name]

test_predictions = best_model.predict(X_test)

print("\nBEST KERNEL:", best_name)
print("Final Test Accuracy:", f"{accuracy(y_test, test_predictions):.2f}%")
