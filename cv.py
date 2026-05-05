import numpy as np
from utils import StandardScaler,r2_score
from itertools import product
import pandas as pd


def grid_search_cv_with_results(model_class, param_grid, X, y, k=5):
    X = np.asarray(X)
    y = np.asarray(y)

    keys = list(param_grid.keys())
    values = list(param_grid.values())

    results = []

    for combination in product(*values):
        params = dict(zip(keys, combination))
        scores = []

        indices = np.arange(len(X))
        np.random.shuffle(indices)
        folds = np.array_split(indices, k)

        for i in range(k):
            test_idx = folds[i]
            train_idx = np.hstack([folds[j] for j in range(k) if j != i])

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            sx = StandardScaler().fit(X_train)
            sy = StandardScaler().fit(y_train.reshape(-1, 1))

            X_train_s = sx.transform(X_train)
            X_test_s = sx.transform(X_test)
            y_train_s = sy.transform(y_train.reshape(-1, 1)).ravel()

            model = model_class(**params)
            model.fit(X_train_s, y_train_s)

            pred_s = model.predict(X_test_s)
            pred = sy.inverse_transform(pred_s.reshape(-1, 1)).ravel()

            scores.append(r2_score(y_test, pred))

        mean_score = np.mean(scores)
        std_score = np.std(scores)

        result = params.copy()
        result["mean_r2"] = mean_score
        result["std_r2"] = std_score
        results.append(result)

        print(f"{params} -> R2 = {mean_score:.4f} ± {std_score:.4f}")

    results_df = pd.DataFrame(results)
    best_row = results_df.loc[results_df["mean_r2"].idxmax()]
    best_params = {key: best_row[key] for key in keys}

    return best_params, results_df