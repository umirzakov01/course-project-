import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


import matplotlib.pyplot as plt
from itertools import product


class NeuralNetworkRegressor:
    def __init__(self, input_dim, hidden=64,
                 lr=1e-3, epochs=1000, batch_size=32,
                 seed=42, verbose=True):

        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose

        rng = np.random.default_rng(seed)

        # 1 hidden layer
        self.W1 = rng.normal(0, np.sqrt(2 / input_dim), size=(input_dim, hidden))
        self.b1 = np.zeros((1, hidden))

        # output layer
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), size=(hidden, 1))
        self.b2 = np.zeros((1, 1))

    # ReLU activation
    def relu(self, Z):
        return np.maximum(0, Z)

    def relu_derivative(self, Z):
        return (Z > 0).astype(float)

    # Forward pass
    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        return self.Z2

    # Training
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        n = X.shape[0]
        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            indices = rng.permutation(n)

            for start in range(0, n, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]

                Xb = X[batch_idx]
                yb = y[batch_idx]

                y_hat = self.forward(Xb)
                m = Xb.shape[0]

                # Output layer gradients
                dZ2 = (2 / m) * (y_hat - yb)
                dW2 = self.A1.T @ dZ2
                db2 = dZ2.sum(axis=0, keepdims=True)

                # Hidden layer gradients
                dA1 = dZ2 @ self.W2.T
                dZ1 = dA1 * self.relu_derivative(self.Z1)
                dW1 = Xb.T @ dZ1
                db1 = dZ1.sum(axis=0, keepdims=True)

                # Update
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2

                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1

            if self.verbose and epoch % 100 == 0:
                pred = self.forward(X)
                loss = np.mean((pred - y) ** 2)
                print(f"epoch {epoch:4d}, loss = {loss:.4f}")

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.forward(X).ravel()