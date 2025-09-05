import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    proc = Path("data/processed")

    # --- Histórico (ventas reales) ---
    hist = pd.read_csv(proc / "weekly_features.csv", parse_dates=["date"])
    agg_hist = hist.groupby("date")["sales"].sum().reset_index()

    # --- Forecast futuro ---
    fc = pd.read_csv(proc / "forecast_26w_total.csv", parse_dates=["date"])

    # Última fecha observada
    last_date = agg_hist["date"].max()

    # --- Plot ---
    plt.figure(figsize=(12, 6))
    plt.plot(agg_hist["date"], agg_hist["sales"], label="Ventas reales (histórico)", linewidth=2)
    plt.plot(fc["date"], fc["pred_total"], label="Forecast 26 semanas", linewidth=2, linestyle="--")

    # Línea vertical separando pasado/futuro
    plt.axvline(last_date, color="red", linestyle=":", linewidth=1.5, label="Corte histórico")

    plt.title("Ventas históricas vs Forecast 26 semanas (agregado total)")
    plt.xlabel("Fecha")
    plt.ylabel("Ventas semanales")
    plt.legend()
    plt.tight_layout()

    # Guardar figura
    Path("reports/figs").mkdir(parents=True, exist_ok=True)
    out_path = "reports/figs/forecast_total.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved -> {out_path}")

if __name__ == "__main__":
    main()