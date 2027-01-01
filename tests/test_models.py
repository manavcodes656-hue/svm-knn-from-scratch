from src.kernels import linear_kernel, polynomial_kernel, rbf_kernel
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import train_test_split, standardize
from src.knn import (
    euclidean_distance,
    manhattan_distance,
    get_nearest_neighbors,
    majority_vote,
    KNNClassifier,
)
from src.kernels import linear_kernel, polynomial_kernel, rbf_kernel
from src.svm import LinearSVM
from src.kernel_svm import KernelSVM


class TestPreprocessing(unittest.TestCase):

    def test_train_test_split_shapes(self):
        X = np.arange(40).reshape(10, 4)
        y = np.arange(10)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.assertEqual(X_train.shape, (8, 4))
        self.assertEqual(X_test.shape, (2, 4))
        self.assertEqual(len(y_train), 8)
        self.assertEqual(len(y_test), 2)

    def test_invalid_split_size(self):
        X = np.ones((10, 2))
        y = np.ones(10)

        with self.assertRaises(ValueError):
            train_test_split(X, y, test_size=1.5)

    def test_standardization(self):
        X_train = np.array([[1, 10], [2, 20], [3, 30]], dtype=float)
        X_test = np.array([[4, 40]], dtype=float)

        train_scaled, test_scaled = standardize(X_train, X_test)

        np.testing.assert_allclose(train_scaled.mean(axis=0), [0, 0])
        np.testing.assert_allclose(train_scaled.std(axis=0), [1, 1])
        self.assertEqual(test_scaled.shape, (1, 2))


class TestKNN(unittest.TestCase):

    def test_distance_calculations(self):
        a = np.array([1, 2])
        b = np.array([4, 6])

        self.assertAlmostEqual(euclidean_distance(a, b), 5.0)
        self.assertAlmostEqual(manhattan_distance(a, b), 7.0)

    def test_nearest_neighbors(self):
        X = np.array([[1, 1], [2, 2], [5, 5]])
        query = np.array([1.5, 1.5])

        neighbors = get_nearest_neighbors(
            X, query, 2, euclidean_distance
        )

        self.assertEqual([index for _, index in neighbors], [0, 1])

    def test_majority_vote(self):
        neighbors = [(0.1, 0), (0.2, 1), (0.3, 2)]
        labels = np.array(["A", "A", "B"])

        self.assertEqual(majority_vote(neighbors, labels), "A")

    def test_classifier_prediction(self):
        X = np.array([[0, 0], [1, 1], [5, 5], [6, 6]])
        y = np.array(["A", "A", "B", "B"])

        model = KNNClassifier(k=3)
        model.fit(X, y)

        predictions = model.predict(np.array([[0.5, 0.5], [5.5, 5.5]]))

        np.testing.assert_array_equal(predictions, ["A", "B"])

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            KNNClassifier(k=0)


class TestKernels(unittest.TestCase):

    def setUp(self):
        self.X = np.array([[1, 2], [3, 4]], dtype=float)

    def test_linear_kernel(self):
        result = linear_kernel(self.X, self.X)

        self.assertEqual(result.shape, (2, 2))
        np.testing.assert_allclose(result, self.X @ self.X.T)

    def test_polynomial_kernel(self):
        result = polynomial_kernel(self.X, self.X)

        self.assertEqual(result.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(result)))

    def test_rbf_kernel(self):
        result = rbf_kernel(self.X, self.X)

        self.assertEqual(result.shape, (2, 2))
        np.testing.assert_allclose(np.diag(result), [1, 1])
        np.testing.assert_allclose(result, result.T)


class TestLinearSVM(unittest.TestCase):

    def setUp(self):
        self.X = np.array([
            [2, 2], [3, 3], [-2, -2], [-3, -3]
        ], dtype=float)

        self.y = np.array([1, 1, -1, -1])

    def test_training_and_prediction(self):
        model = LinearSVM(epochs=1000)
        model.fit(self.X, self.y)

        predictions = model.predict(self.X)

        np.testing.assert_array_equal(predictions, self.y)

    def test_margin(self):
        model = LinearSVM(epochs=1000)
        model.fit(self.X, self.y)

        self.assertGreater(model.calculate_margin(), 0)

    def test_prediction_before_training(self):
        model = LinearSVM()

        with self.assertRaises(ValueError):
            model.predict(self.X)



class TestKernelSVM(unittest.TestCase):

    def test_training_and_prediction(self):
        X = np.array([
            [2, 2], [3, 3], [-2, -2], [-3, -3]
        ], dtype=float)

        y = np.array([1, 1, -1, -1])

        model = KernelSVM(kernel=rbf_kernel, C=1.0)
        model.fit(X, y)

        predictions = model.predict(X)

        np.testing.assert_array_equal(predictions, y)

    def test_prediction_before_training(self):
        model = KernelSVM(kernel=rbf_kernel)

        with self.assertRaises(ValueError):
            model.predict(np.array([[1, 2]]))



if __name__ == "__main__":
    unittest.main(verbosity=2)
