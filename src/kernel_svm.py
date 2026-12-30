import numpy as np
from src.kernels import linear_kernel


class KernelSVM:
    def __init__(
        self,
        C=1.0,
        kernel=linear_kernel,
        tolerance=0.001,
        epsilon=0.00001,
        max_passes=10,
        random_state=42
    ):
        self.C = C
        self.kernel = kernel
        self.tolerance = tolerance
        self.epsilon = epsilon
        self.max_passes = max_passes
        self.random_state = random_state

        self.alphas = None
        self.bias = 0.0
        self.X_train = None
        self.y_train = None
        self.support_vector_indices = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError("Binary labels must be -1 or +1.")

        if self.C <= 0:
            raise ValueError("C must be positive.")

        n_samples = len(X)

        self.X_train = X
        self.y_train = y
        self.alphas = np.zeros(n_samples)
        self.bias = 0.0

        # Calculate the training kernel matrix.
        K = self.kernel(X, X)

        rng = np.random.default_rng(self.random_state)

        passes = 0

        while passes < self.max_passes:
            num_changed = 0

            for i in range(n_samples):
                # Prediction error for sample i.
                prediction_i = np.sum(
                    self.alphas * y * K[:, i]
                ) + self.bias

                error_i = prediction_i - y[i]

                violates_kkt = (
                    (y[i] * error_i < -self.tolerance
                     and self.alphas[i] < self.C)
                    or
                    (y[i] * error_i > self.tolerance
                     and self.alphas[i] > 0)
                )

                if not violates_kkt:
                    continue

                # Select a second sample, j.
                j = rng.integers(0, n_samples - 1)

                if j >= i:
                    j += 1

                prediction_j = np.sum(
                    self.alphas * y * K[:, j]
                ) + self.bias

                error_j = prediction_j - y[j]

                alpha_i_old = self.alphas[i]
                alpha_j_old = self.alphas[j]

                # Calculate the allowed alpha range.
                if y[i] != y[j]:
                    L = max(
                        0,
                        alpha_j_old - alpha_i_old
                    )
                    H = min(
                        self.C,
                        self.C + alpha_j_old - alpha_i_old
                    )
                else:
                    L = max(
                        0,
                        alpha_i_old + alpha_j_old - self.C
                    )
                    H = min(
                        self.C,
                        alpha_i_old + alpha_j_old
                    )

                if L == H:
                    continue

                # Calculate eta.
                eta = (
                    2 * K[i, j]
                    - K[i, i]
                    - K[j, j]
                )

                if eta >= 0:
                    continue

                # Update alpha j.
                alpha_j_new = (
                    alpha_j_old
                    - y[j] * (error_i - error_j) / eta
                )

                alpha_j_new = np.clip(alpha_j_new, L, H)

                if abs(alpha_j_new - alpha_j_old) < self.epsilon:
                    continue

                # Update alpha i.
                alpha_i_new = (
                    alpha_i_old
                    + y[i] * y[j]
                    * (alpha_j_old - alpha_j_new)
                )

                # Calculate the two possible bias values.
                b1 = (
                    self.bias
                    - error_i
                    - y[i] * (alpha_i_new - alpha_i_old) * K[i, i]
                    - y[j] * (alpha_j_new - alpha_j_old) * K[i, j]
                )

                b2 = (
                    self.bias
                    - error_j
                    - y[i] * (alpha_i_new - alpha_i_old) * K[i, j]
                    - y[j] * (alpha_j_new - alpha_j_old) * K[j, j]
                )

                if 0 < alpha_i_new < self.C:
                    self.bias = b1
                elif 0 < alpha_j_new < self.C:
                    self.bias = b2
                else:
                    self.bias = (b1 + b2) / 2

                self.alphas[i] = alpha_i_new
                self.alphas[j] = alpha_j_new

                num_changed += 1

            if num_changed == 0:
                passes += 1
            else:
                passes = 0

        # Identify actual dual support vectors.
        self.support_vector_indices = np.where(
            self.alphas > self.epsilon
        )[0]

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)

        support_indices = self.support_vector_indices

        support_X = self.X_train[support_indices]
        support_y = self.y_train[support_indices]
        support_alphas = self.alphas[support_indices]

        K = self.kernel(X, support_X)

        return (
            K @ (support_alphas * support_y)
            + self.bias
        )

    def predict(self, X):
        scores = self.decision_function(X)

        return np.where(scores >= 0, 1, -1)
