import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tree import DecisionTreeRegressor

class RandomForestRegressor:


    def __init__(self, n_estimators=100, max_features="sqrt",
                 min_samples_leaf=10, max_depth=None,
                 splitter="best", bootstrap=True, random_state=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.splitter = splitter
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees = []

    def _resolve_max_features(self, p):
        mf = self.max_features
        if mf == "sqrt": return max(1, int(np.sqrt(p)))
        if mf == "log2": return max(1, int(np.log2(p)))
        if isinstance(mf, float): return max(1, int(mf * p))
        if isinstance(mf, int): return mf
        return p

    @staticmethod
    def _repopulate_leaves(tree, X, y):

        groups = {}
        for i, x in enumerate(X):
            leaf = tree._route(x, tree.root)
            groups.setdefault(id(leaf), [leaf, []])[1].append(i)

        def walk(n):
            if n.is_leaf:
                hit = groups.get(id(n))
                if hit is None:
                    n.sample_indices = np.array([], dtype=int)
                else:
                    idx = np.array(hit[1])
                    n.sample_indices = idx
                    n.value = float(y[idx].mean())
            else:
                walk(n.left); walk(n.right)
        walk(tree.root)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, p = X.shape
        mf = self._resolve_max_features(p)
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            seed = int(rng.integers(0, 2 ** 31 - 1))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            )
            if self.bootstrap:
                bs = rng.integers(0, n, size=n)
                tree.fit(X[bs], y[bs])
                self._repopulate_leaves(tree, X, y)
            else:
                tree.fit(X, y)
            self.trees.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros(len(X))
        for t in self.trees:
            out += t.predict(X)
        return out / len(self.trees)

    def leaf_indices_per_tree(self, x):
        return [t.leaf_indices(x) for t in self.trees]
