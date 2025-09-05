# src/features/build_features.py
import argparse, os, math
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from src.utils.io import ensure_dir

def add_time_signals(df, date_col):
    dt = pd.to_datetime(df[date_col])
    try:
        # Pandas moderno (>=1.1)
        df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    except AttributeError:
        # Fallback para versiones viejas
        df["weekofyear"] = dt.dt.week.astype(int)
    df["month"] = dt.dt.month.astype(int)
    df["sin_woy"] = np.sin(2*np.pi*df["weekofyear"]/52.0)
    df["cos_woy"] = np.cos(2*np.pi*df["weekofyear"]/52.0)
    return df

def make_lags_rollings(df, group_cols, target, lags, rollings):
    df = df.sort_values(group_cols + ["date"])
    g = df.groupby(group_cols, group_keys=False)
    for l in lags:
        df[f"{target}_lag_{l}"] = g[target].shift(l)
    for spec in rollings:
        win = spec["window"]
        stats = spec["stats"]
        r = g[target].shift(1).rolling(win)  # shift(1) para no fugar
        if "mean" in stats:
            df[f"{target}_roll{win}_mean"] = r.mean()
        if "std" in stats:
            df[f"{target}_roll{win}_std"] = r.std()
    return df

def aggregate_to_weekly(sales_df, time_col, store_col, target, freq):
    sales_df[time_col] = pd.to_datetime(sales_df[time_col])
    sales_df.set_index(time_col, inplace=True)
    agg = (sales_df
           .groupby(store_col)
           .resample(freq)[target].sum()
           .reset_index()
           .rename(columns={time_col: "date"}))
    return agg

def main(cfg):
    raw = Path(cfg["paths"]["raw"])
    out_dir = Path(cfg["paths"]["processed"])
    ensure_dir(out_dir.as_posix())

    # Cargar dataset principal (ajusta nombres en params.yaml si difieren)
    sales = pd.read_csv(raw / "data.csv")
    sales = sales.rename(columns={cfg["project"]["time_col"]: "date",
                                  cfg["project"]["store_id_col"]: "store_nbr",
                                  cfg["project"]["target"]: "sales"})
    # Asegurar tipo datetime para poder detectar semana incompleta
    sales["date"] = pd.to_datetime(sales["date"])
    raw_max_date = sales["date"].max()

    # Agregación semanal por tienda
    weekly = aggregate_to_weekly(sales, "date", "store_nbr", "sales", cfg["project"]["freq"])

    # Señales de tiempo
    if cfg["features"].get("add_time_signals", True):
        weekly = add_time_signals(weekly, "date")

    # Lags/Rollings
    weekly = make_lags_rollings(
        weekly, ["store_nbr"], "sales",
        cfg["features"]["lags"],
        cfg["features"]["rollings"],
    )
    
    last_week_start = weekly["date"].max()
    # Para semanas W-MON, la semana completa cubre [start, start+6]
    if raw_max_date < (last_week_start + pd.Timedelta(days=6)):
        weekly = weekly[weekly["date"] != last_week_start]
        print(f"Info: última semana {last_week_start.date()} eliminada por estar incompleta (raw_max={raw_max_date.date()}).")

    # Guardar
    weekly = weekly.sort_values(["date", "store_nbr"])
    out_path = out_dir / "weekly_features.csv"
    weekly.to_csv(out_path, index=False)
    print(f"Saved: {out_path}  rows={len(weekly)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/params.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg)
