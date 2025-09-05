import argparse, yaml, pandas as pd, numpy as np
from pathlib import Path
import joblib

def main(cfg):
    model_art = joblib.load("models/model_lgbm.joblib")
    model = model_art["model"]
    features = model_art["features"]
    df = pd.read_csv(Path(cfg["paths"]["processed"]) / "weekly_features.csv")
    X = df[features].copy()
    preds_log = model.predict(X)
    preds = np.expm1(preds_log) if cfg["features"].get("log1p_target", True) else preds_log
    out = Path(cfg["paths"]["processed"]) / "in_sample_predictions.csv"
    pd.DataFrame({"pred": preds}).to_csv(out, index=False)
    print(f"Saved -> {out} (in-sample). Para pronóstico de 26 semanas debes construir features futuras según escenarios).")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/params.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg)
