
import numpy as np


class LinearSVM:

    def __init__(self, learning_rate=0.001, lambda_param=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X, y):

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.epochs):

            for index, sample in enumerate(X):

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

        return self

    def predict(self, X):

        predictions = np.dot(X, self.weights) + self.bias

        return np.sign(predictions)
