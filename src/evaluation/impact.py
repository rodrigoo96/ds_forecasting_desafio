# src/evaluation/impact.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def lagged_corr(x, y, max_lag=12):
    """Correlación de ventas con oil/promos en rezagos 0..max_lag (semanas)."""
    rows = []
    # Alineamos para evitar corridas por NaN en los primeros lags
    x = x.reset_index(drop=True)
    y = y.reset_index(drop=True)
    for k in range(0, max_lag+1):
        # Compara x[t] con y[t-k]
        xs = x[max_lag:]
        ys = y.shift(k)[max_lag:]
        c = np.corrcoef(xs, ys)[0,1]
        rows.append({"lag_weeks": k, "corr": c})
    return pd.DataFrame(rows)

def main():
    proc = Path("data/processed")
    df = pd.read_csv(proc / "weekly_features_with_externals.csv", parse_dates=["date"])

    # Agregado total por fecha (ventas y externas)
    agg_cols = ["sales"]
    if "oil" in df.columns: agg_cols.append("oil")
    if "promo" in df.columns: agg_cols.append("promo")
    agg = df.groupby("date")[agg_cols].sum().reset_index()

    Path("reports/figs").mkdir(parents=True, exist_ok=True)

    # --- Correlaciones en nivel (lag=0) ---
    corr_oil = agg[["sales","oil"]].corr().iloc[0,1] if "oil" in agg.columns else None
    corr_promo = agg[["sales","promo"]].corr().iloc[0,1] if "promo" in agg.columns else None
    print("Corr(sales, oil)  =", corr_oil)
    print("Corr(sales, promo)=", corr_promo)

    # --- Correlaciones con rezagos ---
    if "oil" in agg.columns:
        corr_lags_oil = lagged_corr(agg["sales"], agg["oil"], max_lag=12)
        corr_lags_oil.to_csv(proc / "impact_corr_lags_oil.csv", index=False)
        corr_lags_oil.plot(x="lag_weeks", y="corr", marker="o", figsize=(8,4), title="Correlación ventas vs oil por rezago (semanas)")
        plt.tight_layout(); plt.savefig("reports/figs/impact_corr_lags_oil.png", dpi=150); plt.close()

    if "promo" in agg.columns:
        corr_lags_promo = lagged_corr(agg["sales"], agg["promo"], max_lag=12)
        corr_lags_promo.to_csv(proc / "impact_corr_lags_promo.csv", index=False)
        corr_lags_promo.plot(x="lag_weeks", y="corr", marker="o", figsize=(8,4), title="Correlación ventas vs promo por rezago (semanas)")
        plt.tight_layout(); plt.savefig("reports/figs/impact_corr_lags_promo.png", dpi=150); plt.close()

    # --- Series comparadas ---
    if "oil" in agg.columns:
        fig, ax1 = plt.subplots(figsize=(12,5))
        ax1.plot(agg["date"], agg["sales"], label="Ventas", linewidth=2)
        ax2 = ax1.twinx()
        ax2.plot(agg["date"], agg["oil"], label="Oil", linestyle="--")
        ax1.set_title("Ventas vs Precio del petróleo (agregado)")
        ax1.set_xlabel("Fecha"); ax1.set_ylabel("Ventas"); ax2.set_ylabel("Oil")
        fig.tight_layout(); plt.savefig("reports/figs/impact_oil_timeseries.png", dpi=150); plt.close()

    if "promo" in agg.columns:
        plt.figure(figsize=(12,5))
        plt.plot(agg["date"], agg["sales"], label="Ventas", linewidth=2)
        plt.plot(agg["date"], agg["promo"], label="Promos", linestyle="--")
        plt.title("Ventas vs Promociones (agregado)")
        plt.xlabel("Fecha"); plt.ylabel("Nivel")
        plt.legend(); plt.tight_layout()
        plt.savefig("reports/figs/impact_promos_timeseries.png", dpi=150); plt.close()

    print("Saved figures in reports/figs and lag tables in data/processed")

if __name__ == "__main__":
    main()