
import numpy as np
from src.kernel_svm import KernelSVM


class OneVsRestSVM:

    def __init__(self, kernel, C=1.0):
        self.kernel = kernel
        self.C = C
        self.models = []
        self.classes = None

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.models = []

        for cls in self.classes:
            binary_y = np.where(y == cls, 1, -1)

            model = KernelSVM(
                C=self.C,
                kernel=self.kernel,
                max_passes=10
            )

            model.fit(X, binary_y)
            self.models.append(model)

        return self

    def predict(self, X):
        scores = np.column_stack([
            model.decision_function(X)
            for model in self.models
        ])

        return self.classes[np.argmax(scores, axis=1)]
