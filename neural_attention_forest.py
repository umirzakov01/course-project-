import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error

class NeuralAttentionForest:
    """
    NAF-1 with a single linear "attention" projection (16 units), built on
    top of an already-fitted RandomForestRegressor.

    Forward pass for query x (paper §3-§4):

        Per-tree (Att, shared parameters theta):
            h(x)  = W_theta x + b_theta                    in R^16
            s_j   = h(x) . h(x_j) / sqrt(16)               for j in J_k(x)
            a_j   = softmax_j(s_j)
            A_k(x) = sum_j a_j * x_j                       (R^d)
            B_k(x) = sum_j a_j * y_j                       (scalar)

        Global (GAtt, parameters psi):
            g(x)  = W_psi x + b_psi                        in R^16
            s_k   = g(x) . g(A_k(x)) / sqrt(16)            for k = 1..T
            b_k   = softmax_k(s_k)
            x_hat = sum_k b_k * A_k(x)                     (R^d)
            y_hat = sum_k b_k * B_k(x)                     (scalar)

        Loss (eq. 13 with a single lambda):
            L = (y_hat - y)^2 + lam * || x_hat - x ||^2

    Notes:
      * Trees are NOT retrained - only theta and psi are learned.
      * `exclude_self=True` removes index i from J_k(x_i) during training
        so the model can't trivially attend to the query itself
        (the paper's "s\\w" notation in eq. 12). VERY important for the
        train/test gap to make sense.
    """

    def __init__(self, forest, hidden=16, lr=5e-3, epochs=150,
                 batch_size=32, lam=0.05, exclude_self=True,
                 seed=0, verbose=False):
        self.forest = forest
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.lam = lam
        self.exclude_self = exclude_self
        self.seed = seed
        self.verbose = verbose

    # ---- parameters ----
    def _init_params(self, d):
        torch.manual_seed(self.seed)
        s = 1.0 / np.sqrt(d)
        # Per-tree (theta) parameters - shared across all trees.
        self.W_theta = (torch.randn(d, self.hidden) * s).requires_grad_()
        self.b_theta = torch.zeros(self.hidden, requires_grad=True)
        # Global attention (psi) parameters.
        self.W_psi = (torch.randn(d, self.hidden) * s).requires_grad_()
        self.b_psi = torch.zeros(self.hidden, requires_grad=True)

    def _params(self):
        return [self.W_theta, self.b_theta, self.W_psi, self.b_psi]

    def _h(self, X):  # per-tree projection (eqs. 5-6)
        return X @ self.W_theta + self.b_theta

    def _g(self, X):  # global projection (eqs. 7-8)
        return X @ self.W_psi + self.b_psi

    # ---- forward for a single query ----
    def _forward_one(self, x_t, X_t, y_t, H_train, J_per_tree, exclude_idx=None):
        sqrt_h = float(np.sqrt(self.hidden))
        h_x = self._h(x_t.unsqueeze(0)).squeeze(0)            # (hidden,)

        A_list, B_list = [], []
        for J_k in J_per_tree:
            if exclude_idx is not None and len(J_k) > 0:
                J_k = J_k[J_k != exclude_idx]
            if len(J_k) == 0:
                A_list.append(x_t)
                B_list.append(torch.tensor(0.0))
                continue
            J = torch.as_tensor(J_k, dtype=torch.long)
            X_leaf = X_t[J]                                    # (r, d)
            y_leaf = y_t[J]                                    # (r,)
            scores = (H_train[J] @ h_x) / sqrt_h               # (r,)
            alpha = torch.softmax(scores, dim=0)               # (r,)
            A_list.append((alpha.unsqueeze(1) * X_leaf).sum(0))
            B_list.append((alpha * y_leaf).sum())

        A = torch.stack(A_list, 0)                              # (T, d)
        B = torch.stack(B_list, 0)                              # (T,)

        g_x = self._g(x_t.unsqueeze(0)).squeeze(0)              # (hidden,)
        g_A = self._g(A)                                        # (T, hidden)
        scores_k = (g_A @ g_x) / sqrt_h                         # (T,)
        beta = torch.softmax(scores_k, dim=0)                   # (T,)

        x_hat = (beta.unsqueeze(1) * A).sum(0)                  # (d,)
        y_hat = (beta * B).sum()                                # ()
        return x_hat, y_hat

    # ---- training ----
    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64).ravel()
        n, d = X_train.shape
        self._init_params(d)

        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.float32)

        if self.verbose:
            print("Caching leaf membership for every (train point, tree) pair ...")
        J_cache = [self.forest.leaf_indices_per_tree(X_train[i]) for i in range(n)]

        opt = torch.optim.Adam(self._params(), lr=self.lr)
        rng = np.random.default_rng(self.seed)

        for epoch in range(self.epochs):
            order = rng.permutation(n)
            running, steps = 0.0, 0
            for s0 in range(0, n, self.batch_size):
                batch = order[s0:s0 + self.batch_size]
                opt.zero_grad()
                # Recompute H_train once per step; gradient flows through it.
                H_train = self._h(X_t)
                losses = []
                for i in batch:
                    x_hat, y_hat = self._forward_one(
                        X_t[i], X_t, y_t, H_train, J_cache[i],
                        exclude_idx=int(i) if self.exclude_self else None,
                    )
                    l = (y_hat - y_t[i]) ** 2
                    if self.lam > 0:
                        l = l + self.lam * ((x_hat - X_t[i]) ** 2).sum()
                    losses.append(l)
                loss = torch.stack(losses).mean()
                loss.backward()
                opt.step()
                running += float(loss.detach()); steps += 1

            if self.verbose and (epoch % max(1, self.epochs // 10) == 0
                                 or epoch == self.epochs - 1):
                print(f"  epoch {epoch:4d}  loss = {running / max(1, steps):.4f}")

        self._X_t = X_t
        self._y_t = y_t
        return self

    # ---- inference ----
    @torch.no_grad()
    def _predict_pair(self, X):
        X = np.asarray(X, dtype=np.float64)
        H_train = self._h(self._X_t)
        x_hats = np.zeros_like(X)
        y_hats = np.zeros(len(X))
        for i, x in enumerate(X):
            J = self.forest.leaf_indices_per_tree(x)
            x_t = torch.tensor(x, dtype=torch.float32)
            x_hat, y_hat = self._forward_one(
                x_t, self._X_t, self._y_t, H_train, J, exclude_idx=None
            )
            x_hats[i] = x_hat.numpy()
            y_hats[i] = float(y_hat)
        return x_hats, y_hats

    def predict(self, X):
        return self._predict_pair(X)[1]

    def reconstruct(self, X):
        """Return x_hat. Useful for the example-based explanation in §5."""
        return self._predict_pair(X)[0]