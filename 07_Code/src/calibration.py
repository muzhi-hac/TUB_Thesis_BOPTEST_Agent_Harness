"""Conformalized quantile regression (CQR, Romano et al. 2019).

Correction terms are estimated on the validation set and applied unchanged to
the test set. Three variants:

- "sym":      one score E = max(P10 - y, y - P90), interval widened by Q on both sides.
- "asym":     lower and upper sides calibrated separately (misses are mostly above P90).
- "asym_grp": like "asym", but separately for hours the model PREDICTS as active
              (P50 > threshold) and inactive. Groups use the prediction, not the
              true load, so the rule can be applied at test time.

Caveat: conformal guarantees assume exchangeable calibration and test points;
hourly data are autocorrelated, so the nominal level is approximate.
"""
import numpy as np


def _conformal_quantile(scores, level):
    """Finite-sample corrected empirical quantile: ceil((n+1)*level)/n."""
    scores = np.sort(np.asarray(scores))
    n = len(scores)
    if n == 0:
        return 0.0
    k = int(np.ceil((n + 1) * level))
    return float(scores[min(k, n) - 1])


def fit(y_val, p10_val, p90_val, method="asym", coverage=0.8, p50_val=None, threshold=None):
    """Return correction parameters fitted on validation data."""
    y, lo, hi = map(np.asarray, (y_val, p10_val, p90_val))
    alpha = 1 - coverage
    if method == "sym":
        return {"method": method, "q": _conformal_quantile(np.maximum(lo - y, y - hi), coverage)}
    if method == "asym":
        return {"method": method,
                "q_lo": _conformal_quantile(lo - y, 1 - alpha / 2),
                "q_hi": _conformal_quantile(y - hi, 1 - alpha / 2)}
    if method == "asym_grp":
        grp = np.asarray(p50_val) > threshold
        params = {"method": method, "threshold": threshold}
        for name, mask in (("active", grp), ("inactive", ~grp)):
            params[name] = fit(y[mask], lo[mask], hi[mask], "asym", coverage)
            params[name]["n_val"] = int(mask.sum())
        return params
    raise ValueError(method)


def apply(params, p10, p50, p90):
    """Apply fitted corrections; returns (p10, p50, p90), lower bound clipped at 0."""
    p10, p50, p90 = (np.asarray(a, dtype=float).copy() for a in (p10, p50, p90))
    m = params["method"]
    if m == "sym":
        p10, p90 = p10 - params["q"], p90 + params["q"]
    elif m == "asym":
        p10, p90 = p10 - params["q_lo"], p90 + params["q_hi"]
    elif m == "asym_grp":
        grp = p50 > params["threshold"]
        for name, mask in (("active", grp), ("inactive", ~grp)):
            p10[mask] -= params[name]["q_lo"]
            p90[mask] += params[name]["q_hi"]
    # Keep the interval valid and non-negative.
    p10 = np.clip(np.minimum(p10, p50), 0, None)
    p90 = np.maximum(p90, p50)
    return p10, p50, p90


def grouped(y, predictions, threshold, blocks=None):
    """Out-of-block calibration for validation. Also return frozen all-val parameters."""
    y, P = np.asarray(y), np.asarray(predictions)
    def estimate(mask):
        return fit(y[mask], P[mask, 0], P[mask, 2], "asym_grp",
                   p50_val=P[mask, 1], threshold=threshold)
    params = estimate(slice(None))
    if blocks is None:
        return params
    blocks = np.asarray(blocks)
    if len(np.unique(blocks)) < 2 or len(blocks) != len(y):
        raise ValueError("Need at least two aligned calibration blocks")
    out = np.empty_like(P, dtype=float)
    for b in np.unique(blocks):
        mask = blocks == b
        out[mask] = np.column_stack(apply(estimate(~mask), *P[mask].T))
    return out, params
