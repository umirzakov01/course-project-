import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


import matplotlib.pyplot as plt
from itertools import product


class Node:
    def __init__(self):
        self.is_leaf = False
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None


class DecisionTreeRegressor:
    def __init__(self, min_samples_leaf=10, max_depth=None):
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.root = None

    def sse(self, y):
        if len(y) == 0:
            return 0.0
        mean_y = np.mean(y)
        return np.sum((y - mean_y) ** 2)

    def find_best_split(self, X, y, indices):
        best_feature = None
        best_threshold = None
        best_score = np.inf

        n, p = X[indices].shape

        if n < 2 * self.min_samples_leaf:
            return None, None

        for feature in range(p):
            values = X[indices, feature]
            order = np.argsort(values)

            sorted_values = values[order]
            sorted_y = y[indices][order]

            for k in range(self.min_samples_leaf, n - self.min_samples_leaf + 1):
                if sorted_values[k] == sorted_values[k - 1]:
                    continue

                threshold = 0.5 * (sorted_values[k] + sorted_values[k - 1])

                left_y = sorted_y[:k]
                right_y = sorted_y[k:]

                score = self.sse(left_y) + self.sse(right_y)

                if score < best_score:
                    best_score = score
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def grow_tree(self, X, y, indices, depth):
        node = Node()

        if (
            len(indices) < 2 * self.min_samples_leaf
            or np.var(y[indices]) < 1e-12
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            node.is_leaf = True
            node.value = float(np.mean(y[indices]))
            return node

        feature, threshold = self.find_best_split(X, y, indices)

        if feature is None:
            node.is_leaf = True
            node.value = float(np.mean(y[indices]))
            return node

        left_indices = indices[X[indices, feature] <= threshold]
        right_indices = indices[X[indices, feature] > threshold]

        node.feature = feature
        node.threshold = threshold
        node.left = self.grow_tree(X, y, left_indices, depth + 1)
        node.right = self.grow_tree(X, y, right_indices, depth + 1)

        return node
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        self.root = self.grow_tree(
            X,
            y,
            np.arange(len(X)),
            depth=0
        )

        return self

    def predict_one(self, x):
        node = self.root

        while not node.is_leaf:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node.value

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.array([self.predict_one(x) for x in X])
    def _route(self, x, node=None):
        if node is None:
            node = self.root

        while not node.is_leaf:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node
    def leaf_indices(self, x):
        return self._route(x, self.root).sample_indices

    

    