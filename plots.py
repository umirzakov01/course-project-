import matplotlib.pyplot as plt

def plot_cv_results(results_df, param_name, title):
    grouped = results_df.groupby(param_name)["mean_r2"].mean().reset_index()

    plt.figure(figsize=(7, 5))
    plt.plot(grouped[param_name].astype(str), grouped["mean_r2"], marker="o")
    plt.xlabel(param_name)
    plt.ylabel("Mean CV R²")
    plt.title(title)
    plt.grid(True)
    plt.show()