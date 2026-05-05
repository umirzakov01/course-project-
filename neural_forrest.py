import numpy as np


import numpy as np


import numpy as np


class NeuralForestRegressor:
    """
    Neural Forest with tree activators.

    Model:
        z_m(x) = 1{x_j <= gamma_m}
        y_hat = beta_0 + z(x)^T beta

    Here M = n_features = number of hidden tree features.
    """

    def __init__(self, n_features=50, n_thresholds=20, ridge=1e-6, seed=42):
        self.n_features = n_features
        self.n_thresholds = n_thresholds
        self.ridge = ridge
        self.seed = seed

        self.stumps = []
        self.beta = None

    def _tree_feature(self, X, feature_idx, threshold):
        return (X[:, feature_idx] <= threshold).astype(float)

    def _candidate_thresholds(self, x_col):
        percentiles = np.linspace(5, 95, self.n_thresholds)
        return np.percentile(x_col, percentiles)

    def _fit_linear_output(self, Z, y):
        Z_aug = np.hstack([np.ones((Z.shape[0], 1)), Z])

        p = Z_aug.shape[1]
        I = np.eye(p)
        I[0, 0] = 0.0

        self.beta = np.linalg.inv(Z_aug.T @ Z_aug + self.ridge * I) @ Z_aug.T @ y

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        n, p = X.shape
        self.stumps = []

        Z = np.empty((n, 0))
        residual = y.copy()

        for _ in range(self.n_features):
            best_feature = None
            best_threshold = None
            best_loss = np.inf

            for j in range(p):
                for threshold in self._candidate_thresholds(X[:, j]):
                    z = self._tree_feature(X, j, threshold)

                    left = residual[z == 1]
                    right = residual[z == 0]

                    if len(left) == 0 or len(right) == 0:
                        continue

                    loss = np.sum((left - left.mean()) ** 2) + np.sum((right - right.mean()) ** 2)

                    if loss < best_loss:
                        best_loss = loss
                        best_feature = j
                        best_threshold = threshold

            self.stumps.append((best_feature, best_threshold))

            new_z = self._tree_feature(X, best_feature, best_threshold).reshape(-1, 1)
            Z = np.hstack([Z, new_z])

            self._fit_linear_output(Z, y)

            Z_aug = np.hstack([np.ones((n, 1)), Z])
            residual = y - Z_aug @ self.beta

        return self

    def _transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        Z = np.zeros((X.shape[0], len(self.stumps)))

        for m, (feature_idx, threshold) in enumerate(self.stumps):
            Z[:, m] = self._tree_feature(X, feature_idx, threshold)

        return Z

    def predict(self, X):
        Z = self._transform(X)
        Z_aug = np.hstack([np.ones((Z.shape[0], 1)), Z])
        return Z_aug @ self.beta