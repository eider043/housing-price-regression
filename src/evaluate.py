import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

os.makedirs("../outputs", exist_ok=True)

def evaluate_all(trained_models, X_test, y_test):
    """
    Evalua todos los modelos en test set.
    Genera tabla de metricas y graficas comparativas.
    """
    metrics = []

    for name, info in trained_models.items():
        model = info["model"]
        y_pred = model.predict(X_test)

        metrics.append({
            "Model": name,
            "R2": r2_score(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "MAE": mean_absolute_error(y_test, y_pred),
            "CV_R2": info["cv_r2_mean"]
        })

    df_metrics = pd.DataFrame(metrics).sort_values("R2", ascending=False)
    df_metrics.to_csv("../outputs/model_metrics.csv", index=False)
    print("\n--- Resultados en Test Set ---")
    print(df_metrics.to_string(index=False))
    return df_metrics

def plot_results(trained_models, X_test, y_test, df_metrics):
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig)

    # 1. Comparacion R2
    ax1 = fig.add_subplot(gs[0, :2])
    colors = ["#2ecc71" if r == df_metrics["R2"].max() else "#3498db" for r in df_metrics["R2"]]
    bars = ax1.barh(df_metrics["Model"], df_metrics["R2"], color=colors, edgecolor="white")
    ax1.set_title("Comparacion R2 por Modelo (Test Set)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("R2 Score")
    ax1.set_xlim(0, 1.05)
    for bar, val in zip(bars, df_metrics["R2"]):
        ax1.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:.4f}", va="center", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    # 2. RMSE vs MAE
    ax2 = fig.add_subplot(gs[0, 2])
    x = range(len(df_metrics))
    ax2.bar([i - 0.2 for i in x], df_metrics["RMSE"], width=0.4, label="RMSE", color="#e74c3c", alpha=0.8)
    ax2.bar([i + 0.2 for i in x], df_metrics["MAE"], width=0.4, label="MAE", color="#f39c12", alpha=0.8)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([m.split()[0] for m in df_metrics["Model"]], rotation=45)
    ax2.set_title("RMSE vs MAE por Modelo", fontsize=13, fontweight="bold")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    # 3. Predicho vs Real - mejor modelo
    best_name = df_metrics.iloc[0]["Model"]
    best_model = trained_models[best_name]["model"]
    y_pred_best = best_model.predict(X_test)

    ax3 = fig.add_subplot(gs[1, :2])
    ax3.scatter(y_test, y_pred_best, alpha=0.4, color="#9b59b6", s=15)
    mn, mx = y_test.min(), y_test.max()
    ax3.plot([mn, mx], [mn, mx], "r--", lw=2, label="Prediccion perfecta")
    ax3.set_xlabel("Valores reales")
    ax3.set_ylabel("Valores predichos")
    ax3.set_title(f"Real vs Predicho — {best_name}", fontsize=13, fontweight="bold")
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4. Residuos
    ax4 = fig.add_subplot(gs[1, 2])
    residuals = y_test - y_pred_best
    ax4.hist(residuals, bins=40, color="#1abc9c", edgecolor="white", alpha=0.8)
    ax4.axvline(0, color="red", linestyle="--", lw=2)
    ax4.set_title("Distribucion de Residuos", fontsize=13, fontweight="bold")
    ax4.set_xlabel("Residuo")
    ax4.set_ylabel("Frecuencia")
    ax4.grid(alpha=0.3)

    plt.suptitle("Analisis Comparativo de Modelos de Regresion", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig("../outputs/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Graficas guardadas en ../outputs/")

def plot_feature_importance(trained_models, feature_names):
    """Importancia de variables del mejor modelo de ensamble."""
    for name in ["Gradient Boosting", "Random Forest"]:
        if name in trained_models:
            model = trained_models[name]["model"]
            importances = pd.Series(model.feature_importances_, index=feature_names)
            importances = importances.sort_values(ascending=True)

            fig, ax = plt.subplots(figsize=(10, 6))
            importances.plot(kind="barh", ax=ax, color="#3498db", edgecolor="white")
            ax.set_title(f"Importancia de Variables — {name}", fontsize=13, fontweight="bold")
            ax.set_xlabel("Importancia relativa")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"../outputs/feature_importance_{name.replace(' ','_').lower()}.png",
                        dpi=150, bbox_inches="tight")
            plt.show()
            break