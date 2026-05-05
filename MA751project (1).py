#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error


#%%
# # ---------------------------------------------------------------
# #  0. Utility
# # ---------------------------------------------------------------

def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


class StandardScaler:
    """Per-feature (X-mean) / X-std. Same idea on 1-D y if you want."""
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        # avoid div-by-zero on constant columns
        self.std_ = np.where(self.std_ < 1e-12, 1.0, self.std_)
        return self
    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
    def inverse_transform(self, X):
        return np.asarray(X, dtype=np.float64) * self.std_ + self.mean_
    def fit_transform(self, X):
        return self.fit(X).transform(X)

#%%
# # ---------------------------------------------------------------
# #  1. Decision tree (regression)
# # ---------------------------------------------------------------

class _Node:
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right",
                 "value", "sample_indices")
    def __init__(self):
        self.is_leaf = False
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.sample_indices = None


class DecisionTreeRegressor:
    """Regression tree. splitter='best' = CART; splitter='random' = ERT-style."""

    def __init__(self, max_features=None, min_samples_leaf=10,
                 max_depth=None, splitter="best", random_state=None):
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.splitter = splitter
        self.rng = np.random.default_rng(random_state)

    @staticmethod
    def _sse(y):
        if len(y) == 0:
            return 0.0
        m = y.mean()
        return float(((y - m) ** 2).sum())

    def _find_split(self, X, y, idx):
        n = len(idx)
        if n < 2 * self.min_samples_leaf:
            return None
        p = X.shape[1]
        if self.max_features is None or self.max_features >= p:
            feats = np.arange(p)
        else:
            feats = self.rng.choice(p, size=self.max_features, replace=False)

        Xi, yi = X[idx], y[idx]
        best_score, best = np.inf, None

        for f in feats:
            v = Xi[:, f]
            if self.splitter == "random":
                lo, hi = v.min(), v.max()
                if lo == hi:
                    continue
                t = float(self.rng.uniform(lo, hi))
                lm = v <= t
                if lm.sum() < self.min_samples_leaf or (~lm).sum() < self.min_samples_leaf:
                    continue
                score = self._sse(yi[lm]) + self._sse(yi[~lm])
                if score < best_score:
                    best_score, best = score, (f, t)
            else:
                order = np.argsort(v)
                vs, ys = v[order], yi[order]
                for k in range(self.min_samples_leaf, n - self.min_samples_leaf + 1):
                    if vs[k] == vs[k - 1]:
                        continue
                    t = 0.5 * (vs[k] + vs[k - 1])
                    score = self._sse(ys[:k]) + self._sse(ys[k:])
                    if score < best_score:
                        best_score, best = score, (f, t)
        return best

    def _grow(self, X, y, idx, depth):
        node = _Node()
        node.sample_indices = idx
        if (self.max_depth is not None and depth >= self.max_depth) \
                or len(idx) < 2 * self.min_samples_leaf \
                or np.var(y[idx]) < 1e-12:
            node.is_leaf = True
            node.value = float(y[idx].mean()) if len(idx) else 0.0
            return node
        split = self._find_split(X, y, idx)
        if split is None:
            node.is_leaf = True
            node.value = float(y[idx].mean()) if len(idx) else 0.0
            return node
        f, t = split
        v = X[idx, f]
        node.feature = f
        node.threshold = t
        node.left = self._grow(X, y, idx[v <= t], depth + 1)
        node.right = self._grow(X, y, idx[v > t], depth + 1)
        return node

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.root = self._grow(X, y, np.arange(len(X)), 0)
        return self

    def _route(self, x, node):
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._route(x, self.root).value for x in X])

    def leaf_indices(self, x):
        return self._route(x, self.root).sample_indices

#%%
# # ---------------------------------------------------------------
# #  2. Random forest (regression)
# # ---------------------------------------------------------------
class RandomForestRegressor:
    """
    Bagged ensemble of regression trees. After fitting, each tree's leaves
    hold the indices of the *full* training set that route there - which is
    what the NAF needs in order to compute J_k(x).
    """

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
        """
        After fitting on a bootstrap sample, route every original training
        example through the tree, then rewrite each leaf's index list and
        value to reflect the FULL training set. Without this step the
        attention layer has nothing meaningful to attend over.
        """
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
                max_features=mf, min_samples_leaf=self.min_samples_leaf,
                max_depth=self.max_depth, splitter=self.splitter,
                random_state=seed,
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
        """[J_1(x), ..., J_T(x)] - each entry is an ndarray of training indices."""
        return [t.leaf_indices(x) for t in self.trees]

#%%
# # ---------------------------------------------------------------
# #  3. Neural Attention Forest (NAF-1)
# # ---------------------------------------------------------------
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

#%%
# # ---------------------------------------------------------------
# #  Experiment with Boston Housing
# # ---------------------------------------------------------------

if __name__ == "__main__":
 
    print("Loading Boston Housing ...")
    df = pd.read_csv(
        filepath_or_buffer="http://lib.stat.cmu.edu/datasets/boston",
        delim_whitespace=True,
        skiprows=21,
        header=None,
    )
 
    columns = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
        'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV',
    ]
 
    # Flatten all the values into a single long list and remove the nulls
    values_w_nulls = df.values.flatten()
    all_values = values_w_nulls[~np.isnan(values_w_nulls)]
 
    # Reshape the values to have 14 columns and make a new df out of them
    df = pd.DataFrame(
        data=all_values.reshape(-1, len(columns)),
        columns=columns,
    )
    # Convert to numpy arrays so the rest of the pipeline (X[tr], etc.) works.
    X = df.drop('MEDV', axis=1).values
    y = df['MEDV'].values
    print(f"  shape: X={X.shape}, y={y.shape}")
 
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_tr = int(0.8 * len(X))
    tr, te = perm[:n_tr], perm[n_tr:]
    X_tr, X_te = X[tr], X[te]
    y_tr, y_te = y[tr], y[te]
 
    # Standardize with TRAIN statistics only (no leakage).
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(y_tr.reshape(-1, 1))
    X_tr_s, X_te_s = sx.transform(X_tr), sx.transform(X_te)
    y_tr_s = sy.transform(y_tr.reshape(-1, 1)).ravel()
 
    # ---- Random Forest baseline (paper config: 100 trees, sqrt features) ----
    print("\n== Random Forest (100 trees, min_samples_leaf=10) ==")
    rf = RandomForestRegressor(
        n_estimators=50, max_features="sqrt",
        min_samples_leaf=10, splitter="best", random_state=0,
    ).fit(X_tr_s, y_tr_s)
    rf_pred = sy.inverse_transform(rf.predict(X_te_s).reshape(-1, 1)).ravel()
    print(f"  R^2 (test) = {r2_score(y_te, rf_pred):.4f}")
    print(f" MSE(test) = {mean_squared_error(y_te, rf_pred):.4f}")
    print(f" MAE(test) = {mean_absolute_error(y_te, rf_pred):.4f}")
 
    # ---- NAF-1 on top of the same RF ----
    print("\n== NAF-1 on top of the same RF ==")
    naf = NeuralAttentionForest(
        forest=rf, hidden=16, lr=5e-3, epochs=50,
        batch_size=32, lam=0.05, exclude_self=True,
        seed=0, verbose=True,
    ).fit(X_tr_s, y_tr_s)
    naf_pred = sy.inverse_transform(naf.predict(X_te_s).reshape(-1, 1)).ravel()
    print(f"  R^2 (test) = {r2_score(y_te, naf_pred):.4f}")
    print(f" MSE(test) = {mean_squared_error(y_te, naf_pred):.4f}")
    print(f" MAE(test) = {mean_absolute_error(y_te, naf_pred):.4f}")

    '''
    # ---- Same thing on top of an ERT (paper's other reported config) ----
    print("\n== NAF-1 on top of an ERT (random splitter) ==")
    ert = RandomForestRegressor(
        n_estimators=100, max_features="sqrt",
        min_samples_leaf=10, splitter="random", random_state=0,
    ).fit(X_tr_s, y_tr_s)
    ert_pred = sy.inverse_transform(ert.predict(X_te_s).reshape(-1, 1)).ravel()
    print(f"  Original ERT R^2 (test) = {r2_score(y_te, ert_pred):.4f}")
    naf_ert = NeuralAttentionForest(
        forest=ert, hidden=16, lr=5e-3, epochs=150,
        batch_size=32, lam=0.05, exclude_self=True,
        seed=0, verbose=False,
    ).fit(X_tr_s, y_tr_s)
    naf_ert_pred = sy.inverse_transform(naf_ert.predict(X_te_s).reshape(-1, 1)).ravel()
    print(f"  NAF-1 (ERT) R^2 (test) = {r2_score(y_te, naf_ert_pred):.4f}")
    '''