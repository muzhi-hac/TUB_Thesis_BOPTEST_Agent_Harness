"""LightGBM quantile baseline under the blocked split, both buildings.

For every building and available load:
  1. train P10 / P50 / P90 models on `train` hours,
  2. predict `val` and `test`, sort crossing quantiles, clip at 0,
  3. fit CQR corrections on `val`, apply them to `test`,
  4. report metrics on `test` for: raw, sym, asym, asym_grp.

Run from the repo root:  python 07_Code/experiments/run_lightgbm.py
Outputs: 07_Code/experiments/results/lightgbm_<date>.csv and .md
"""
import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
import calibration  # noqa: E402
from features import available_loads, build_features  # noqa: E402
from metrics import QUANTILES, evaluate  # noqa: E402
from splits import make_split_labels  # noqa: E402

DATA = REPO / "06_Data"
OUT = REPO / "07_Code" / "experiments" / "results"
BUILDINGS = ["office_multizone_office_simple_air", "residential_bestest_hydronic_heat_pump"]
ACTIVE_THRESHOLD_KW = 0.5      # open decision: fixed kW vs. scaled per building/load
METHODS = ["raw", "sym", "asym", "asym_grp"]
LGB_PARAMS = dict(objective="quantile", n_estimators=400, learning_rate=0.05, num_leaves=31,
                  min_child_samples=20, random_state=0, deterministic=True, force_row_wise=True,
                  num_threads=4, verbose=-1)


def predict_quantiles(X_tr, y_tr, X_list):
    preds = [dict() for _ in X_list]
    for q in QUANTILES:
        m = lgb.LGBMRegressor(alpha=q, **LGB_PARAMS).fit(X_tr, y_tr)
        for p, X in zip(preds, X_list):
            p[q] = m.predict(X)
    out = []
    for p in preds:
        stacked = np.sort(np.vstack([p[q] for q in QUANTILES]), axis=0)   # fix crossing
        out.append(tuple(np.clip(stacked, 0, None)))
    return out


def run_building(name):
    df = pd.read_csv(DATA / name / "timeseries.csv")
    labels = make_split_labels(df["sim_time_s"])
    X = build_features(df)
    rows, params_log = [], {}
    for load in available_loads(df):
        # Loads cannot be negative; the residential heating series contains -1e-15 kW
        # floating-point noise when the heat pump is off (4710 h), which would count as
        # "below P10" against predictions clipped at 0.
        y = np.clip(df[load].to_numpy(), 0, None)
        tr, va, te = (labels == "train").to_numpy(), (labels == "val").to_numpy(), (labels == "test").to_numpy()
        t0 = time.perf_counter()
        (v10, v50, v90), (t10, t50, t90) = predict_quantiles(X[tr], y[tr], [X[va], X[te]])
        fit_s = time.perf_counter() - t0
        for method in METHODS:
            if method == "raw":
                p = (t10, t50, t90)
            else:
                prm = calibration.fit(y[va], v10, v90, method, p50_val=v50, threshold=ACTIVE_THRESHOLD_KW)
                params_log[f"{load}/{method}"] = prm
                p = calibration.apply(prm, t10, t50, t90)
            row = {"building": name.split("_")[0], "load": load, "method": method, "fit_seconds": round(fit_s, 1)}
            row.update(evaluate(y[te], *p, active_threshold=ACTIVE_THRESHOLD_KW))
            rows.append(row)
    return rows, params_log


def to_markdown(res):
    pct = ["active_share", "cov_all", "cov_active", "cov_inactive", "miss_above_active",
           "miss_below_active", "CVRMSE_all", "CVRMSE_active"]
    r = res.copy()
    r[pct] = (100 * r[pct]).round(1)
    cols = ["building", "load", "method", "MAE", "CVRMSE_active", "pinball_mean", "cov_all",
            "cov_active", "cov_inactive", "miss_above_active", "miss_below_active",
            "width_active", "width_inactive", "active_share"]
    r = r[cols].round(3)
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in r.to_numpy())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, all_params = [], {}
    for b in BUILDINGS:
        rows, prm = run_building(b)
        all_rows += rows
        all_params[b] = prm
    res = pd.DataFrame(all_rows)
    stem = OUT / f"lightgbm_{date.today().isoformat()}"
    res.to_csv(stem.with_suffix(".csv"), index=False)
    env = {"python": platform.python_version(), "machine": platform.machine(),
           "lightgbm": lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    stem.with_suffix(".json").write_text(json.dumps({"env": env, "cqr_params": all_params,
                                                     "active_threshold_kw": ACTIVE_THRESHOLD_KW}, indent=1))
    md = (f"# LightGBM quantile baseline, blocked split ({date.today().isoformat()})\n\n"
          f"Test set only (2184 h per building). Coverage/miss/share in %, MAE and width in kW. "
          f"Active = true load > {ACTIVE_THRESHOLD_KW} kW. CQR fitted on validation.\n\n"
          f"Environment: {env}\n\n" + to_markdown(res) + "\n")
    stem.with_suffix(".md").write_text(md)
    print(to_markdown(res))


if __name__ == "__main__":
    main()
