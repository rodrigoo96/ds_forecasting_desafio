import argparse, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv(Path("data/processed") / "weekly_features.csv", parse_dates=["date"])
    agg = df.groupby("date")["sales"].sum().reset_index()
    plt.figure()
    plt.plot(agg["date"], agg["sales"])
    plt.title("Ventas agregadas (semanal)")
    plt.xlabel("Fecha")
    plt.ylabel("Ventas")
    Path("reports/figs").mkdir(parents=True, exist_ok=True)
    plt.savefig("reports/figs/series_total.png", bbox_inches="tight")
    print("Saved -> reports/figs/series_total.png")

if __name__ == "__main__":
    main()
