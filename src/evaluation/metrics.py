import numpy as np
import pandas as pd

def wmape(y_true, y_pred, eps=1e-9):
    denom = np.clip(np.abs(y_true).sum(), eps, None)
    return np.abs(y_true - y_pred).sum() / denom

def smape(y_true, y_pred, eps=1e-9):
    num = np.abs(y_pred - y_true)
    denom = (np.abs(y_true) + np.abs(y_pred)) + eps
    return 2.0 * np.mean(num / denom)

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))

METRICS = {
    "wmape": wmape,
    "smape": smape,
    "rmse": rmse,
}
