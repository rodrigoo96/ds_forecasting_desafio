# src/features/build_features_explanatory.py
import argparse
import pandas as pd
import numpy as np
import yaml
from pathlib import Path

def aggregate_to_weekly(sales_df, time_col, store_col, target, freq):
    """Agrega ventas diarias a ventas semanales por tienda."""
    sales_df[time_col] = pd.to_datetime(sales_df[time_col])
    sales_df = sales_df.set_index(time_col)
    agg = (
        sales_df
        .groupby(store_col)
        .resample(freq)[target].sum()
        .reset_index()
        .rename(columns={time_col: "date"})
    )
    return agg

def weekly_oil(oil_df, freq):
    """Agrega oil a semanal (media). Espera columnas: date, dcoilwtico."""
    oil_df = oil_df.rename(columns={"date": "date", "dcoilwtico": "oil"})
    oil_df["date"] = pd.to_datetime(oil_df["date"])
    oil_w = oil_df.set_index("date").resample(freq).mean().reset_index()
    return oil_w

def weekly_promotions(sales_df, time_col, store_col, promo_col, freq):
    df = sales_df[[time_col, store_col, promo_col]].copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df[promo_col] = pd.to_numeric(df[promo_col], errors="coerce").fillna(0)

    df = df.rename(columns={time_col: "date"})
    promo_w = (
        df.set_index("date")
          .groupby(store_col)
          .resample(freq)[promo_col].sum()
          .reset_index()
          .rename(columns={promo_col: "promo"})
    )
    return promo_w

def maybe_drop_incomplete_last_week(weekly_df, raw_max_date):
    last_week_start = weekly_df["date"].max()
    if raw_max_date < (last_week_start + pd.Timedelta(days=6)):
        weekly_df = weekly_df[weekly_df["date"] != last_week_start]
        print(
            f"Info: última semana {last_week_start.date()} eliminada por estar incompleta "
            f"(raw_max={raw_max_date.date()})."
        )
    return weekly_df

def main(cfg_path: str):
    # --- Cargar configuración ---
    cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
    raw_dir = Path(cfg["paths"]["raw"])
    proc_dir = Path(cfg["paths"]["processed"]); proc_dir.mkdir(parents=True, exist_ok=True)
    freq = cfg["project"]["freq"]

    time_col = cfg["project"]["time_col"]
    store_col = cfg["project"]["store_id_col"]
    target = cfg["project"]["target"]

    columns_opt = cfg.get("columns_optional", {}) or {}
    promo_col = columns_opt.get("promo_col", "")

    # --- Cargar datos crudos ---
    data_name = (cfg.get("raw_files", {}) or {}).get("data", "data.csv")
    sales = pd.read_csv(raw_dir / data_name)
    # Estandarizar nombres base
    sales = sales.rename(columns={time_col: "date", store_col: "store_nbr", target: "sales"})
    sales["date"] = pd.to_datetime(sales["date"])
    raw_max_date = sales["date"].max()

    # --- DEBUG YAML y columnas ---
    print(f"[DEBUG] promo_col desde YAML: '{promo_col}'")
    print(f"[DEBUG] Columnas reales en sales: {list(sales.columns)}")

    # Fallback: si promo_col viene vacío, pero existe 'onpromotion' en el CSV, usarlo
    if not promo_col and "onpromotion" in sales.columns:
        promo_col = "onpromotion"
        print("[INFO] promo_col vacío en YAML, usando fallback 'onpromotion' detectado en CSV.")

    # --- Agregación semanal de ventas ---
    weekly = aggregate_to_weekly(sales, "date", "store_nbr", "sales", freq)

    # --- Integrar OIL (si existe archivo) ---
    oil_name = (cfg.get("raw_files", {}) or {}).get("oil", "oil.csv")
    oil_path = raw_dir / oil_name
    if oil_path.exists():
        oil = pd.read_csv(oil_path)
        oil_w = weekly_oil(oil, freq)
        weekly = weekly.merge(oil_w, on="date", how="left")
    else:
        print("Warning: oil.csv no encontrado; columna 'oil' no será creada.")

    # --- Integrar PROMO (match exacto) ---
    if promo_col:
        if promo_col in sales.columns:
            print(f"[INFO] Usando columna de promociones '{promo_col}'.")
            promo_w = weekly_promotions(sales, "date", "store_nbr", promo_col, freq)
            weekly = weekly.merge(promo_w, on=["date", "store_nbr"], how="left")
        else:
            print(
                f"Warning: columna '{promo_col}' no encontrada en sales; 'promo' no será creada."
            )
    else:
        print("Warning: 'promo_col' no definido en params.yaml; 'promo' no será creada.")

    # --- Eliminar última semana incompleta ---
    weekly = maybe_drop_incomplete_last_week(weekly, raw_max_date)

    # --- Guardar dataset extendido para análisis (NO reemplaza weekly_features.csv) ---
    weekly = weekly.sort_values(["date", "store_nbr"])
    out_path = proc_dir / "weekly_features_with_externals.csv"
    weekly.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}  rows={len(weekly)}  cols={len(weekly.columns)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/params.yaml")
    args = ap.parse_args()
    main(args.config)
