import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    proc = Path("data/processed")

    df = pd.read_csv(proc / "weekly_features.csv", parse_dates=["date"])

    preds = pd.read_csv(proc / "in_sample_predictions.csv")

    df["pred"] = preds["pred"].values

    # --- Gráfico agregado total ---
    agg = df.groupby("date")[["sales","pred"]].sum().reset_index()

    plt.figure(figsize=(12,5))
    plt.plot(agg["date"], agg["sales"], label="Ventas reales", linewidth=2)
    plt.plot(agg["date"], agg["pred"], label="Predicciones in-sample", linewidth=2, linestyle="--")
    plt.title("Ventas reales vs. predicciones in-sample (total)")
    plt.xlabel("Fecha")
    plt.ylabel("Ventas semanales")
    plt.legend()
    plt.tight_layout()
    Path("reports/figs").mkdir(parents=True, exist_ok=True)
    plt.savefig("reports/figs/in_sample_total.png", dpi=150)
    print("Saved -> reports/figs/in_sample_total.png")

    # --- Gráfico ejemplo por tienda ---
    store_id = df["store_nbr"].unique()[0]
    one_store = df[df["store_nbr"] == store_id]

    plt.figure(figsize=(12,5))
    plt.plot(one_store["date"], one_store["sales"], label="Ventas reales")
    plt.plot(one_store["date"], one_store["pred"], label="Predicciones")
    plt.title(f"Ventas vs. predicciones (store_nbr={store_id})")
    plt.xlabel("Fecha")
    plt.ylabel("Ventas semanales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"reports/figs/in_sample_store{store_id}.png", dpi=150)
    print(f"Saved -> reports/figs/in_sample_store{store_id}.png")

if __name__ == "__main__":
    main()
