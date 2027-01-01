
import numpy as np


class LinearSVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, epochs=1000):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if lambda_param <= 0:
            raise ValueError("Lambda parameter must be positive.")
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("Epochs must be a positive integer.")

        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.is_fitted = False

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("X must be 2D and y must be 1D.")
        if len(X) != len(y) or len(X) == 0:
            raise ValueError("X and y must have equal, non-zero sample counts.")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Input data must contain only finite values.")
        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError("Labels must contain only -1 and +1.")
        if len(np.unique(y)) != 2:
            raise ValueError("Training data must contain both classes.")

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        rng = np.random.default_rng(42)

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)

            for index in indices:
                sample = X[index]
                condition = y[index] * (
                    np.dot(sample, self.weights) + self.bias
                )

                if condition >= 1:
                    dw = self.lambda_param * self.weights
                    db = 0
                else:
                    dw = (
                        self.lambda_param * self.weights
                        - y[index] * sample
                    )
                    db = -y[index]

                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

        self.is_fitted = True
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError("Train the model before making predictions.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.weights):
            raise ValueError("X must be 2D with the same features as training data.")
        if not np.all(np.isfinite(X)):
            raise ValueError("Input data must contain only finite values.")

        predictions = np.dot(X, self.weights) + self.bias
        return np.where(predictions >= 0, 1, -1)

    def calculate_margin(self):
        if not self.is_fitted:
            raise ValueError("Train the model before calculating the margin.")

        weight_norm = np.linalg.norm(self.weights)

        if weight_norm == 0:
            raise ValueError("Weights are zero; margin cannot be calculated.")

        return 2 / weight_norm

    def identify_support_vectors(self, X, y, tolerance=0.1):
        if not self.is_fitted:
            raise ValueError("Train the model first.")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("Invalid input shapes.")
        if tolerance < 0:
            raise ValueError("Tolerance must be non-negative.")

        decision_values = np.dot(X, self.weights) + self.bias
        functional_margins = y * decision_values
        support_mask = functional_margins <= 1 + tolerance

        return X[support_mask], y[support_mask]
