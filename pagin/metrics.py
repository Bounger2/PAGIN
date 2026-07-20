"""Evaluation metrics for traffic forecasting."""

from __future__ import annotations

from typing import Dict

import numpy as np


def masked_metrics(y_pred: np.ndarray, y_true: np.ndarray, threshold: float = 1.0, eps: float = 1e-5) -> Dict[str, float]:
    """Compute MAE/RMSE/masked-MAPE with invalid or near-zero targets excluded."""
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if finite_mask.sum() == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE(%)": np.nan}

    yp = y_pred[finite_mask]
    yt = y_true[finite_mask]
    mae = np.mean(np.abs(yp - yt))
    rmse = np.sqrt(np.mean((yp - yt) ** 2))
    mape_mask = np.abs(yt) > threshold
    if mape_mask.sum() == 0:
        mape = np.nan
    else:
        mape = np.mean(np.abs((yp[mape_mask] - yt[mape_mask]) / (np.abs(yt[mape_mask]) + eps))) * 100.0
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE(%)": float(mape) if np.isfinite(mape) else np.nan}
