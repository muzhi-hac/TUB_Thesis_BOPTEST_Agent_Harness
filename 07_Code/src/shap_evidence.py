"""SHAP evidence for WP2/WP3 in a model-independent format.

The raw attribution matrix (hours x features, in kW of the P50 prediction) is
condensed into a top-k summary for a case window:

    [{"feature": "T_out_24h", "mean_value": -6.3, "typical_value": 1.2,
      "mean_contribution_kw": 3.41, "direction": "raises prediction"}, ...]

`typical_value` is the training mean of the feature, so the LLM can see whether
the input was unusual. Any model can produce this format; for LightGBM the
attributions come from the built-in TreeSHAP (`pred_contrib=True`), which is
exact and fast. Other models would need KernelSHAP / DeepSHAP (WP1 cost metric).
"""
import numpy as np
import pandas as pd


def lightgbm_contributions(lgb_model, X):
    """TreeSHAP contributions of a fitted LGBMRegressor. Returns (contrib DataFrame, base value)."""
    raw = lgb_model.booster_.predict(X, pred_contrib=True)
    contrib = pd.DataFrame(raw[:, :-1], columns=X.columns, index=X.index)
    return contrib, float(raw[0, -1])


def summarize(contrib, X_window, train_means, top_k=5):
    """Top-k features by mean absolute contribution over the window."""
    mean_abs = contrib.abs().mean().sort_values(ascending=False)
    out = []
    for feat in mean_abs.index[:top_k]:
        c = float(contrib[feat].mean())
        out.append({
            "feature": feat,
            "mean_value": round(float(X_window[feat].mean()), 2),
            "typical_value": round(float(train_means[feat]), 2),
            "mean_contribution_kw": round(c, 2),
            "direction": "raises prediction" if c > 0 else "lowers prediction",
        })
    return out


def check_additivity(contrib, base, prediction, tol=1e-3):
    """TreeSHAP is exact: base + sum(contributions) == raw prediction (before clipping)."""
    return np.allclose(base + contrib.sum(axis=1).to_numpy(), prediction, atol=tol)
