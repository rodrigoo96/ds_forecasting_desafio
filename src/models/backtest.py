import argparse, yaml, pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from src.evaluation.metrics import METRICS
from src.models.train import build_dataset, train_model

def rolling_backtests(df, cfg):
    # Suponemos df con columnas: date, store_nbr, sales y features
    df = df.sort_values(["date", "store_nbr"]).reset_index(drop=True)
    horizon = cfg["validation"]["horizon"]
    n_bt = cfg["validation"]["n_backtests"]

    # Cortes temporales aproximados por índice
    split_size = int(len(df["date"].unique()) / (n_bt + 1))
    dates = sorted(df["date"].unique())

    results = []
    for i in range(n_bt):
        cutoff_idx = (i + 1) * split_size
        cutoff_date = dates[cutoff_idx]
        train = df[df["date"] <= cutoff_date].copy()
        test = df[(df["date"] > cutoff_date)].copy()
        future_dates = sorted(test["date"].unique())[:horizon]
        test = test[test["date"].isin(future_dates)].copy()
        if test.empty:
            break

        X_tr, y_tr, feats = build_dataset(train, cfg, is_train=True)
        model = train_model(X_tr, y_tr, cfg)

        X_te, y_te, _ = build_dataset(test, cfg, is_train=False, features=feats)
        preds_log = model.predict(X_te)

        if cfg["features"].get("log1p_target", True):
            y_te_orig = np.expm1(y_te)       # ventas reales
            preds_orig = np.expm1(preds_log) # predicciones reales
        else:
            y_te_orig = y_te
            preds_orig = preds_log

        row = {"cutoff_date": str(cutoff_date)}
        for m in cfg["validation"]["metrics"]:
            row[m] = METRICS[m](y_te_orig, preds_orig)
        results.append(row)
        print(f"Backtest {i+1}/{n_bt} @ {cutoff_date}: " + ", ".join([f"{k}={row[k]:.4f}" for k in cfg["validation"]["metrics"]]))
    return pd.DataFrame(results)

def main(cfg):
    df = pd.read_csv(Path(cfg["paths"]["processed"]) / "weekly_features.csv", parse_dates=["date"])
    res = rolling_backtests(df, cfg)
    out = Path(cfg["paths"]["processed"]) / "backtests.csv"
    res.to_csv(out, index=False)
    print(f"Saved backtest summary -> {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/params.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg)
