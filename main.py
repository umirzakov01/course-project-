from data import load_boston, train_test_split
from utils import StandardScaler, r2_score, evaluate_model
from nn import NeuralNetworkRegressor
from tree import DecisionTreeRegressor
from cv import grid_search_cv_with_results
from random_forest import RandomForestRegressor
from plots import plot_cv_results
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from neural_forrest import NeuralForestRegressor
from neural_attention_forest import NeuralAttentionForest
import torch
if __name__ == "__main__":
    X, y = load_boston()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, seed=42
    )

    # Scaling train/test split
    sx = StandardScaler().fit(X_train)
    sy = StandardScaler().fit(y_train.reshape(-1, 1))

    X_train_s = sx.transform(X_train)
    X_test_s = sx.transform(X_test)
    y_train_s = sy.transform(y_train.reshape(-1, 1)).ravel()

    results = []
    
    # #Decision Tree CV 
    # param_grid_tree = {
    #     "min_samples_leaf": [2,3, 5, 10, 20],
    #     "max_depth": [3, 5,7, 10, None]
    # }

    # best_tree_params, tree_results = grid_search_cv_with_results(
    #     DecisionTreeRegressor,
    #     param_grid_tree,
    #     X_train,
    #     y_train,
    #     k=5
    # )


    # plot_cv_results(
    #     tree_results,
    #     "min_samples_leaf",
    #     "Decision Tree: CV R² vs min_samples_leaf"
    # )

    # plot_cv_results(
    #     tree_results,
    #     "max_depth",
    #     "Decision Tree: CV R² vs max_depth"
    # )

    # tree = DecisionTreeRegressor(
    #     min_samples_leaf=int(best_tree_params["min_samples_leaf"]),
    #     max_depth=None if pd.isna(best_tree_params["max_depth"]) else int(best_tree_params["max_depth"])
    # )
    # results=[]

    # results.append(
    #     evaluate_model(
    #         "Decision Tree",
    #         tree,
    #         X_train_s,
    #         y_train_s,
    #         X_test_s,
    #         y_test,
    #         sy
    #     )
        
    # )

    # Random Forrest 
    # print("RANDOM Forrest")


    # param_grid_rf = {
    #     "n_estimators": [25, 50],
    #     "max_features": ["sqrt"],
    #     "min_samples_leaf": [2, 5],
    #     "max_depth": [5, 10],
    #     "splitter": ["best"],
    #     "bootstrap": [True],
    #     "random_state": [42]
    # }

    
    # best_rf_params, rf_results = grid_search_cv_with_results(
    #     RandomForestRegressor,
    #     param_grid_rf,
    #     X_train,
    #     y_train,
    #     k=5
    # )

    # print("\nBest RF Params:", best_rf_params)

    # plot_cv_results(
    #     rf_results,
    #     "n_estimators",
    #     "Random Forest: CV R² vs n_estimators"
    # )

    # plot_cv_results(
    #     rf_results,
    #     "min_samples_leaf",
    #     "Random Forest: CV R² vs min_samples_leaf"
    # )

    # plot_cv_results(
    #     rf_results,
    #     "max_depth",
    #     "Random Forest: CV R² vs max_depth"
    # )

    # rf = RandomForestRegressor(
    #     n_estimators=int(best_rf_params["n_estimators"]),
    #     max_features=best_rf_params["max_features"],
    #     min_samples_leaf=int(best_rf_params["min_samples_leaf"]),
    #     max_depth=None if pd.isna(best_rf_params["max_depth"]) else int(best_rf_params["max_depth"]),
    #     splitter=best_rf_params["splitter"],
    #     bootstrap=bool(best_rf_params["bootstrap"]),
    #     random_state=42
    # )

    # results.append(
    #     evaluate_model(
    #         "Random Forest",
    #         rf,
    #         X_train_s,
    #         y_train_s,
    #         X_test_s,
    #         y_test,
    #         sy
    #     )
    # )


    # shallow neural network 


    # print("\nRunning CV for Neural Network...")

    # param_grid_nn = {
    #     "input_dim": [X_train.shape[1]],
    #     "hidden": [32, 64, 128],
    #     "lr": [5e-4, 1e-3],
    #     "epochs": [300],
    #     "batch_size": [32]
    # }

    # best_nn_params, nn_results = grid_search_cv_with_results(
    #     NeuralNetworkRegressor,
    #     param_grid_nn,
    #     X_train,
    #     y_train,
    #     k=5
    # )

    # print("\nBest NN Params:", best_nn_params)

    # plot_cv_results(
    #     nn_results,
    #     "hidden",
    #     "Neural Network: CV R² vs hidden1"
    # )

   

    # plot_cv_results(
    #     nn_results,
    #     "lr",
    #     "Neural Network: CV R² vs learning rate"
    # )

    # nn = NeuralNetworkRegressor(
    #     input_dim=X_train_s.shape[1],
    #     hidden=int(best_nn_params["hidden"]),
    #     lr=float(best_nn_params["lr"]),
    #     epochs=int(best_nn_params["epochs"]),
    #     batch_size=int(best_nn_params["batch_size"]),
    #     seed=42,
    #     verbose=True
    # )

    # results.append(
    #     evaluate_model(
    #         "Neural Network",
    #         nn,
    #         X_train_s,
    #         y_train_s,
    #         X_test_s,
    #         y_test,
    #         sy
    #     )
    # )


    # param_grid_nf = {
    # "n_features": [5, 10, 20, 50,60,70,80,90,100,140,150]
    # }

    # best_nf_params, nf_results = grid_search_cv_with_results(
    #     NeuralForestRegressor,
    # param_grid_nf,
    # X_train,
    # y_train,
    # k=5)


    # plot_cv_results(nf_results, "n_features", "Neural Forest: CV R² vs M")

    # Neural  Forest


    # param_grid_nf = {
    # "n_features": [5, 10, 20, 50, 100, 150],
    # "n_thresholds": [20],
    # "ridge": [1e-6],
    # "seed": [42]
    # }

    # best_nf_params, nf_results = grid_search_cv_with_results(
    # NeuralForestRegressor,
    # param_grid_nf,
    # X_train,
    # y_train,
    # k=5
    # )

    # plot_cv_results(
    # nf_results,
    # "n_features",
    # "Neural Forest: CV R² vs M"
    # )

    # nf = NeuralForestRegressor(
    # n_features=int(best_nf_params["n_features"]),
    # n_thresholds=int(best_nf_params["n_thresholds"]),
    # ridge=float(best_nf_params["ridge"]),
    # seed=42
    # )

    # results.append(
    # evaluate_model(
    #     "Neural Forest",
    #     nf,
    #     X_train_s,
    #     y_train_s,
    #     X_test_s,
    #     y_test,
    #     sy
    # )
    # )
    #Neural Attention Forest
    # def naf_hidden_cv(X, y, k=3, seed=42):
    #     hidden_values = [8, 16, 32]

    #     indices = np.arange(len(X))
    #     rng = np.random.default_rng(seed)
    #     rng.shuffle(indices)
    #     folds = np.array_split(indices, k)

    #     results = []
    #     best_score = -np.inf
    #     best_hidden = None

    #     for hidden in hidden_values:
    #         scores = []
    #         for fold in range(k):
    #             test_idx = folds[fold]
    #             train_idx = np.hstack([folds[j] for j in range(k) if j != fold])

    #             X_train_cv, X_val_cv = X[train_idx], X[test_idx]
    #             y_train_cv, y_val_cv = y[train_idx], y[test_idx]

    #         # scaling
    #             sx = StandardScaler().fit(X_train_cv)
    #             sy = StandardScaler().fit(y_train_cv.reshape(-1, 1))

    #             X_train_cv_s = sx.transform(X_train_cv)
    #             X_val_cv_s = sx.transform(X_val_cv)
    #             y_train_cv_s = sy.transform(y_train_cv.reshape(-1, 1)).ravel()

    #         # base RF (fixed)
    #             base_rf = RandomForestRegressor(
    #             n_estimators=50,
    #             min_samples_leaf=5,
    #             max_depth=10,
    #             bootstrap=True,
    #             random_state=seed
    #             )

    #             base_rf.fit(X_train_cv_s, y_train_cv_s)

    #         # NAF
    #             naf = NeuralAttentionForest(
    #             forest=base_rf,
    #             hidden=hidden,
    #             lr=5e-3,
    #             epochs=30,
    #             batch_size=32,
    #             lam=0.05,
    #             exclude_self=True,
    #             seed=seed,
    #             verbose=False
    #             )

    #             naf.fit(X_train_cv_s, y_train_cv_s)

    #             pred_s = naf.predict(X_val_cv_s)
    #             pred = sy.inverse_transform(pred_s.reshape(-1, 1)).ravel()

    #             scores.append(r2_score(y_val_cv, pred))

    #         mean_r2 = np.mean(scores)
    #         std_r2 = np.std(scores)

    #         results.append({
    #         "hidden": hidden,
    #         "mean_r2": mean_r2,
    #         "std_r2": std_r2
    #         })

    #         print(f"hidden={hidden} -> R2 = {mean_r2:.4f} ± {std_r2:.4f}")

    #         if mean_r2 > best_score:
    #             best_score = mean_r2
    #             best_hidden = hidden

    #     return best_hidden, pd.DataFrame(results)

    # best_hidden, naf_results = naf_hidden_cv(X_train, y_train, k=3)

    # print("\nBest hidden:", best_hidden)



    # base_rf = RandomForestRegressor(
    #    n_estimators=50,
    #    min_samples_leaf=5,
    #    max_depth=10,
    #    bootstrap=True,
    #    random_state=42
    # )

    # base_rf.fit(X_train_s, y_train_s)

    # naf = NeuralAttentionForest(
    # forest=base_rf,
    # hidden=16,
    # lr=5e-3,
    # epochs=50,
    # batch_size=32,
    # lam=0.05,
    # exclude_self=True,
    # seed=42,
    # verbose=True
    # )

    # results.append(
    # evaluate_model(
    #     "Neural Attention Forest",
    #     naf,
    #     X_train_s,
    #     y_train_s,
    #     X_test_s,
    #     y_test,
    #     sy
    #    )
    # )

    # y_pred = naf.predict(X_test_s)
    # y_pred = sy.inverse_transform(y_pred.reshape(-1, 1)).ravel()



    # plt.scatter(y_test, y_pred, alpha=0.6)
    # plt.plot([y_test.min(), y_test.max()],
    #      [y_test.min(), y_test.max()], 'r--')
    # plt.xlabel("True values")
    # plt.ylabel("Predicted values")
    # plt.title("Predicted vs True")
    # plt.savefig("pred_vs_true.png")


    # residuals = y_test - y_pred

    # plt.figure(figsize=(6, 5))
    # plt.scatter(y_pred, residuals, alpha=0.6)
    # plt.axhline(0, linestyle="--")
    # plt.xlabel("Predicted values")
    # plt.ylabel("Residuals")
    # plt.title("NAF: Residual Plot")
    # plt.savefig("naf_residual_plot.png", dpi=300, bbox_inches="tight")
    # plt.show()



    lambda_grid = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    cv_results = []

    for lam in lambda_grid:
        mse_scores = []
        mae_scores = []
        r2_scores = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            rf = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            min_samples_leaf=5,
            bootstrap=True,
            random_state=42
            )
        
            rf.fit(X_train, y_train)

        # Neural Attention Forest
            naf = NeuralAttentionForest(
            forest=rf,
            hidden=16,
            lr=5e-3,
            epochs=50,
            batch_size=32,
            lam=lam,
            exclude_self=True,
            seed=42,
            verbose=False
            )


            naf.fit(X_train, y_train)

            y_pred = naf.predict(X_val)

            mse_scores.append(mean_squared_error(y_val, y_pred))
            mae_scores.append(mean_absolute_error(y_val, y_pred))
            r2_scores.append(r2_score(y_val, y_pred))

        cv_results.append({
        "lambda": lam,
        "CV_MSE": np.mean(mse_scores),
        "CV_MAE": np.mean(mae_scores),
        "CV_R2": np.mean(r2_scores)
        })

    cv_df = pd.DataFrame(cv_results)
    cv_df
    

    

    
    











