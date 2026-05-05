import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


class StandardScaler:
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-12, 1.0, self.std_)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_

    def inverse_transform(self, X):
        return np.asarray(X, dtype=np.float64) * self.std_ + self.mean_

    def fit_transform(self, X):
        return self.fit(X).transform(X)



def evaluate_model(name, model, X_train_s, y_train_s, X_test_s, y_test, sy):
    model.fit(X_train_s, y_train_s)

    pred_s = model.predict(X_test_s)
    pred = sy.inverse_transform(pred_s.reshape(-1, 1)).ravel()

    r2 = r2_score(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    mae = mean_absolute_error(y_test, pred)

    print(f"\n== {name} Results ==")
    print(f"R² test:  {r2:.4f}")
    print(f"MSE test: {mse:.4f}")
    print(f"MAE test: {mae:.4f}")

    return {
        "model": name,
        "R2": r2,
        "MSE": mse,
        "MAE": mae
    }