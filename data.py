import pandas as pd
import numpy as np
def load_boston():
    df=pd.read_csv(
    "http://lib.stat.cmu.edu/datasets/boston",
    sep=r"\s+",
    skiprows=21,
    header=None,
    )

    columns = [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
        "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"
    ]
    df = df.apply(pd.to_numeric, errors='coerce')


    values = df.values.flatten()
    values = values[~np.isnan(values)]

    df = pd.DataFrame(
        values.reshape(-1, len(columns)),
        columns=columns
    )

    X = df.drop("MEDV", axis=1).values
    y = df["MEDV"].values

    return X,y


def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))

    n_test = int(test_size * len(X))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]