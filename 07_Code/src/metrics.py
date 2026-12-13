"""Evaluation metrics for quantile predictions (P10 / P50 / P90).

Coverage and width are reported for all hours and separately for active and
inactive hours, because most heating/cooling hours are near zero and there the
interval is narrower than the numerical noise of the simulation.
"""
import numpy as np

QUANTILES = (0.1, 0.5, 0.9)


def pinball(y, q_pred, alpha):
    diff = y - q_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def coverage(y, lo, hi):
    if len(y) == 0:
        return np.nan
    return float(np.mean((y >= lo) & (y <= hi)))


def evaluate(y, p10, p50, p90, active_threshold):
    """Metrics for one load. `active_threshold` (kW) splits hours by the TRUE load;
    this is only a reporting stratification, never used to make predictions."""
    y, p10, p50, p90 = map(np.asarray, (y, p10, p50, p90))
    act = y > active_threshold
    rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
    out = {
        "n": len(y),
        "RMSE": float(rmse(y, p50)),
        "width_all": float(np.mean(p90 - p10)),
        "interval_score_80": float(np.mean(p90 - p10 + 10 * (np.maximum(p10-y, 0) + np.maximum(y-p90, 0)))) ,
        "active_share": float(act.mean()),
        "MAE": float(np.mean(np.abs(y - p50))),
        "CVRMSE_all": float(rmse(y, p50) / y.mean()) if y.mean() > 0 else np.nan,
        "CVRMSE_active": float(rmse(y[act], p50[act]) / y[act].mean()) if act.any() else np.nan,
        "pinball_mean": float(np.mean([pinball(y, p, a) for p, a in zip((p10, p50, p90), QUANTILES)])),
        "cov_all": coverage(y, p10, p90),
        "cov_active": coverage(y[act], p10[act], p90[act]),
        "cov_inactive": coverage(y[~act], p10[~act], p90[~act]),
        "miss_above_active": float(np.mean(y[act] > p90[act])) if act.any() else np.nan,
        "miss_below_active": float(np.mean(y[act] < p10[act])) if act.any() else np.nan,
        "width_active": float(np.mean((p90 - p10)[act])) if act.any() else np.nan,
        "width_inactive": float(np.mean((p90 - p10)[~act])) if (~act).any() else np.nan,
    }
    return out
