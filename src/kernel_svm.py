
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
        if C <= 0:
            raise ValueError("C must be positive.")

        if tolerance <= 0:
            raise ValueError("Tolerance must be positive.")

        if epsilon <= 0:
            raise ValueError("Epsilon must be positive.")

        if max_passes < 1:
            raise ValueError("max_passes must be at least 1.")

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

        # Optimization diagnostics
        self.n_iter_ = 0
        self.converged_ = False
        self.equality_constraint_error_ = None
        self.max_kkt_violation_ = None
        self.dual_objective_ = None

        self.is_fitted_ = False

    def fit(self, X, y):

        self.is_fitted_ = False
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Validate training data
        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("X must be 2D and y must be 1D.")

        if X.size == 0:
            raise ValueError("Training data cannot be empty.")

        if len(X) != len(y):
            raise ValueError(
                "X and y must have the same number of samples."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values.")

        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError("Binary labels must be -1 or +1.")

        if len(np.unique(y)) != 2:
            raise ValueError(
                "Training data must contain both binary classes."
            )

        n_samples = len(X)

        if n_samples < 2:
            raise ValueError(
                "At least two training samples are required."
            )

        self.X_train = X.copy()
        self.y_train = y.copy()

        self.alphas = np.zeros(n_samples)
        self.bias = 0.0

        # Calculate and validate kernel matrix
        K = np.asarray(self.kernel(X, X), dtype=float)

        if K.shape != (n_samples, n_samples):
            raise ValueError("Invalid kernel matrix shape.")

        if not np.all(np.isfinite(K)):
            raise ValueError(
                "Kernel matrix contains non-finite values."
            )

        if not np.allclose(K, K.T, atol=1e-8):
            raise ValueError("Kernel matrix must be symmetric.")

        # A small alpha step can still change the margin on a large kernel.
        # For a valid kernel, |eta| is at most four times the largest diagonal.
        kernel_scale = max(1.0, np.max(np.diag(K)))
        epsilon = min(self.epsilon * min(1.0, self.C), self.tolerance / (4 * kernel_scale))

        passes = 0
        iterations = 0

        # Simplified SMO optimization
        while passes < self.max_passes:

            num_changed = 0

            # Calculate current predictions and errors
            predictions = K @ (self.alphas * y) + self.bias
            errors = predictions - y

            for i in range(n_samples):

                error_i = errors[i]

                # Check KKT condition
                violates_kkt = (
                    (
                        y[i] * error_i < -self.tolerance
                        and self.alphas[i] < self.C
                    )
                    or
                    (
                        y[i] * error_i > self.tolerance
                        and self.alphas[i] > 0
                    )
                )

                if not violates_kkt:
                    continue

                # Select j using maximum error difference
                candidates = np.arange(n_samples)
                candidates = candidates[candidates != i]

                non_bound = candidates[
                    (self.alphas[candidates] > 0)
                    & (self.alphas[candidates] < self.C)
                ]

                if len(non_bound) > 0:
                    candidates = non_bound

                error_differences = np.abs(
                    error_i - errors[candidates]
                )

                sorted_indices = np.argsort(
                    error_differences
                )[::-1]

                candidates = candidates[sorted_indices]

                # Try alternative candidates if one cannot update
                updated = False

                for j in candidates:

                    error_j = errors[j]

                    alpha_i_old = self.alphas[i]
                    alpha_j_old = self.alphas[j]

                    # Calculate alpha bounds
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

                    # Calculate eta
                    eta = (
                        2 * K[i, j]
                        - K[i, i]
                        - K[j, j]
                    )

                    slope = y[j] * (error_i - error_j)
                    if eta < 0:
                        alpha_j_new = np.clip(alpha_j_old - slope / eta, L, H)
                    else:
                        # For identical points eta is zero. Compare dual gains
                        # at the two bounds instead of dividing by zero.
                        low_step = L - alpha_j_old
                        high_step = H - alpha_j_old
                        low_gain = slope * low_step + 0.5 * eta * low_step ** 2
                        high_gain = slope * high_step + 0.5 * eta * high_step ** 2
                        if max(low_gain, high_gain) <= 0:
                            continue
                        alpha_j_new = H if high_gain > low_gain else L

                    if abs(alpha_j_new - alpha_j_old) < epsilon:
                        continue

                    # Update alpha i
                    alpha_i_new = (
                        alpha_i_old
                        + y[i] * y[j]
                        * (alpha_j_old - alpha_j_new)
                    )

                    # Calculate new bias
                    b1 = (
                        self.bias
                        - error_i
                        - y[i] * (alpha_i_new - alpha_i_old)
                        * K[i, i]
                        - y[j] * (alpha_j_new - alpha_j_old)
                        * K[i, j]
                    )

                    b2 = (
                        self.bias
                        - error_j
                        - y[i] * (alpha_i_new - alpha_i_old)
                        * K[i, j]
                        - y[j] * (alpha_j_new - alpha_j_old)
                        * K[j, j]
                    )

                    if 0 < alpha_i_new < self.C:
                        self.bias = b1

                    elif 0 < alpha_j_new < self.C:
                        self.bias = b2

                    else:
                        self.bias = (b1 + b2) / 2

                    # Store updated multipliers
                    self.alphas[i] = alpha_i_new
                    self.alphas[j] = alpha_j_new

                    num_changed += 1
                    updated = True

                    break

                iterations += 1

                if updated:
                    # Recalculate errors after the update
                    predictions = (
                        K @ (self.alphas * y) + self.bias
                    )

                    errors = predictions - y

            if num_changed == 0:
                passes += 1
            else:
                passes = 0

        self.n_iter_ = iterations

        # Identify dual support vectors
        self.support_vector_indices = np.where(
            self.alphas > epsilon
        )[0]

        # Optimization diagnostics
        self.equality_constraint_error_ = abs(
            np.dot(self.alphas, y)
        )

        final_predictions = (
            K @ (self.alphas * y) + self.bias
        )

        functional_margins = y * final_predictions

        # Calculate KKT violations
        violations = np.zeros(n_samples)

        for i in range(n_samples):

            if self.alphas[i] < epsilon:

                violations[i] = max(
                    0,
                    1 - functional_margins[i]
                )

            elif self.alphas[i] > self.C - epsilon:

                violations[i] = max(
                    0,
                    functional_margins[i] - 1
                )

            else:

                violations[i] = abs(
                    functional_margins[i] - 1
                )

        self.max_kkt_violation_ = np.max(violations)

        # Calculate dual objective
        alpha_y = self.alphas * y

        self.dual_objective_ = (
            np.sum(self.alphas)
            - 0.5 * alpha_y @ K @ alpha_y
        )

        self.converged_ = (
            self.max_kkt_violation_
            <= self.tolerance + 1e-7
        )

        self.is_fitted_ = True

        return self

    def decision_function(self, X):

        if not self.is_fitted_:
            raise ValueError(
                "Model must be fitted before prediction."
            )

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError(
                "Input feature count does not match training data."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values.")

        support_indices = self.support_vector_indices

        if len(support_indices) == 0:
            raise ValueError(
                "No support vectors were identified."
            )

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
