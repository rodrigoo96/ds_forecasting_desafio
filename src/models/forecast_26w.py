import argparse, yaml
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

def add_time_signals(df):
    dt = pd.to_datetime(df["date"])
    try:
        df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    except Exception:
        df["weekofyear"] = dt.dt.week.astype(int)
    df["month"] = dt.dt.month.astype(int)
    df["sin_woy"] = np.sin(2*np.pi*df["weekofyear"]/52.0)
    df["cos_woy"] = np.cos(2*np.pi*df["weekofyear"]/52.0)
    return df

def make_lags_rollings(df, lags, rollings):
    df = df.sort_values(["date"]).copy()
    # LAGS
    for l in lags:
        df[f"sales_lag_{l}"] = df["sales"].shift(l)
    for spec in rollings:
        win, stats = spec["window"], spec["stats"]
        r = df["sales"].shift(1).rolling(win)
        if "mean" in stats:
            df[f"sales_roll{win}_mean"] = r.mean()
        if "std" in stats:
            df[f"sales_roll{win}_std"] = r.std()
    return df

def forecast_store(hist_df, future_dates, model, feat_cols, cfg):
    hist_df = hist_df.sort_values("date").copy()

    store_id = hist_df["store_nbr"].iloc[0]
    static_cols = [c for c in hist_df.columns
                   if c not in ["date","store_nbr","sales"]
                   and hist_df[c].nunique() == 1]
    static_vals = {c: hist_df[c].iloc[0] for c in static_cols}

    work = hist_df[["date","store_nbr","sales"] + static_cols].copy()
    outputs = []

    for d in future_dates:
        new_row = {"date": d, "store_nbr": store_id, "sales": np.nan, **static_vals}
        work = pd.concat([work, pd.DataFrame([new_row])], ignore_index=True)

        tmp = work.copy()
        tmp = add_time_signals(tmp)
        tmp = make_lags_rollings(tmp, cfg["features"]["lags"], cfg["features"]["rollings"])

        X_row = tmp.iloc[[-1]][feat_cols].copy()
        yhat_log = model.predict(X_row.values)
        yhat = np.expm1(yhat_log) if cfg["features"].get("log1p_target", True) else yhat_log
        # Promedio de las últimas 12 semanas reales/predichas:
        tail = work["sales"].dropna().tail(12)
        if len(tail) >= 4:  # solo si hay material suficiente
            base = float(tail.mean())
            cap_lo, cap_hi = 0.65 * base, 1.35 * base   # ±35%
            yhat = float(np.clip(yhat, cap_lo, cap_hi))

        work.loc[work.index[-1], "sales"] = float(yhat)
        outputs.append({"date": d, "store_nbr": store_id, "pred": float(yhat)})

    return pd.DataFrame(outputs)

def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
    proc = Path(cfg["paths"]["processed"])

    # dataset semanal con features históricas
    df = pd.read_csv(proc / "weekly_features.csv", parse_dates=["date"])

    # modelo entrenado + lista de columnas usadas
    art = joblib.load("models/model_lgbm.joblib")
    model = art["model"]
    feat_cols = art["features"]

    # construir rango de fechas futuras
    last_date = df["date"].max()
    freq = cfg["project"]["freq"]
    horizon = int(cfg["project"]["horizon"])
    future_dates = pd.date_range(last_date, periods=horizon+1, freq=freq, inclusive="neither")

    # forecast por tienda
    outs = []
    for store, g in df.groupby("store_nbr"):
        fc = forecast_store(g, future_dates, model, feat_cols, cfg)
        outs.append(fc)
    out = pd.concat(outs, ignore_index=True)

    # agregado total semanal
    total = out.groupby("date")["pred"].sum().reset_index().rename(columns={"pred":"pred_total"})
    total["pred_total"] = total["pred_total"].rolling(3, min_periods=1).mean()

    # guardar
    out_path = proc / "forecast_26w.csv"
    total_path = proc / "forecast_26w_total.csv"
    out.to_csv(out_path, index=False)
    total.to_csv(total_path, index=False)
    print(f"Saved -> {out_path}")
    print(f"Saved -> {total_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/params.yaml")
    args = ap.parse_args()
    main(args.config)