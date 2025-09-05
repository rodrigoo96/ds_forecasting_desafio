import argparse, yaml, pandas as pd, numpy as np
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import train_test_split

def build_dataset(df, cfg, is_train=True, features=None):
    target = "sales"
    drop_cols = ["date", "store_nbr"]
    if features is None:
        features = [c for c in df.columns if c not in drop_cols + [target]]
    X = df[features].copy()
    y = df[target].copy()
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    for c in cat_cols:
        X[c] = X[c].astype("category")
    if cfg["features"].get("log1p_target", True):
        y = np.log1p(y)
    return X, y, features

def train_model(X, y, cfg):
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, shuffle=False)
    params = cfg["model"]
    model = lgb.LGBMRegressor(
        objective="rmse",
        learning_rate=params["learning_rate"],
        n_estimators=params["n_estimators"],
        num_leaves=params["num_leaves"],
        min_data_in_leaf=params["min_data_in_leaf"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        random_state=cfg["project"]["seed"],
    )
    callbacks = [lgb.log_evaluation(period=0)]
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="rmse", callbacks=callbacks)
    return model

def main(cfg):
    df = pd.read_csv(Path(cfg["paths"]["processed"]) / "weekly_features.csv")
    X, y, feats = build_dataset(df, cfg, is_train=True)
    model = train_model(X, y, cfg)
    # Guardado simple
    Path("models").mkdir(exist_ok=True)
    import joblib
    joblib.dump({"model": model, "features": feats, "cfg": cfg}, "models/model_lgbm.joblib")
    print("Saved -> models/model_lgbm.joblib")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/params.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg)
