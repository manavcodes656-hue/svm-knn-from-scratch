
import sys
from pathlib import Path
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_loader import load_digits_data
from src.preprocessing import stratified_split, normalize_pixels
from src.kernels import rbf_kernel
from src.kernel_svm import KernelSVM


df = load_digits_data()

# Use only digits 0 and 1 for this initial test
df = df[df["digit"].isin([0, 1])]

X = df.drop(columns="digit").to_numpy(dtype=float)
y = df["digit"].to_numpy()

# Convert labels to -1 and +1
y = np.where(y == 0, -1, 1)

X_train, X_test, y_train, y_test = stratified_split(
    X, y, test_size=0.2, random_state=42
)

X_train = normalize_pixels(X_train)
X_test = normalize_pixels(X_test)

model = KernelSVM(
    C=1.0,
    kernel=rbf_kernel,
    max_passes=10
)

start = time.time()
model.fit(X_train, y_train)
training_time = time.time() - start

predictions = model.predict(X_test)
accuracy = np.mean(predictions == y_test) * 100

print("RBF KERNEL SVM TEST")
print("--------------------")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Support vectors: {len(model.support_vector_indices)}")
print(f"Iterations: {model.n_iter_}")
print(f"Converged: {model.converged_}")
print(f"Maximum KKT violation: {model.max_kkt_violation_:.6f}")
print(f"Training time: {training_time:.2f} seconds")
