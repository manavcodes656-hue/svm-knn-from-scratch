import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.data_loader import load_iris_data
from src.preprocessing import train_test_split, standardize
from src.svm import LinearSVM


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

X_train, X_test, y_train, y_test = train_test_split(X, y)

X_train, X_test = standardize(X_train, X_test)

model = LinearSVM(
    learning_rate=0.001,
    lambda_param=0.01,
    epochs=1000
)

model.fit(X_train, y_train)

margin = model.calculate_margin()

support_X, support_y = model.identify_support_vectors(
    X_train,
    y_train
)

print("MARGIN WIDTH:", round(margin, 4))

print("TOTAL TRAINING SAMPLES:", len(X_train))

print("SAMPLES CLOSE TO OR INSIDE MARGIN:", len(support_X))

print("\nSUPPORT VECTOR LABELS:")
print(support_y)
