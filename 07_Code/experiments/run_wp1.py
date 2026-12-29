"""WP1 model comparison (fault-free part): 4 candidates + Seasonal-Naive, both buildings.

Per building, load and model (each model fitted in a fresh process to measure memory):
  - fit on `train` (neural models: early stopping on the last 2 training days of each cycle)
  - predict `val` and `test` with realized weather
  - forecasting test: rolling 24 h ahead from 00:00 of each test day, weather replaced by
    a synthetic forecast (forecast_error.py, PROVISIONAL), 3 noise draws
  - cost: fit time, inference time per sample, peak RSS increase
Then, in the main process:
  - CQR (grouped, asymmetric) fitted on `val`, applied to test and forecast predictions
  - detection on test weeks with realized weather; data are fault-free, so every event
    is a false alarm (recall/F1 need the faulty runs)
  - pinball skill score vs. Seasonal-Naive on the forecasting test

Run from the repo root:  python 07_Code/experiments/run_wp1.py
"""
import json
import platform
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "07_Code" / "src"
sys.path.insert(0, str(SRC))
import calibration  # noqa: E402
from detection import detect_events, zscore  # noqa: E402
from features import WEATHER, available_loads, build_features  # noqa: E402
from metrics import evaluate, pinball  # noqa: E402
from models import MODELS, QUANTILES, SeasonalNaive  # noqa: E402
from splits import make_split_labels  # noqa: E402

DATA = REPO / "06_Data"
OUT = REPO / "07_Code" / "experiments" / "results"
BUILDINGS = ["office_multizone_office_simple_air", "residential_bestest_hydronic_heat_pump"]
ACTIVE_KW = 0.5          # active threshold for reporting and CQR grouping (open decision)
W_MIN = 0.5              # floor of the z denominator in kW (open decision)
K_VALUES, D_HOURS, G_HOURS = (2.0, 3.0, 4.0), 3, 6
N_DRAWS = 3
INNER_VAL_DAYS = (11, 12)


def _rss_kb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if platform.system() == "Darwin" else r     # macOS reports bytes


def load_building(folder):
    df = pd.read_csv(DATA / folder / "timeseries.csv")
    labels = make_split_labels(df["sim_time_s"])
    X = build_features(df)
    day = (df["sim_time_s"] - 3600) // 86400
    cycle_day = (day - 365) % 28
    return df, labels, X, day, cycle_day


def run_one(folder, load, model_name):
    """Runs in a fresh process. Returns predictions and cost numbers."""
    sys.path.insert(0, str(SRC))
    df, labels, X, day, cycle_day = load_building(folder)
    y = np.clip(df[load].to_numpy(), 0, None)
    tr, va, te = [(labels == k).to_numpy() for k in ("train", "val", "test")]
    inner = cycle_day[tr].isin(INNER_VAL_DAYS).to_numpy()
    rss0 = _rss_kb()

    model = MODELS[model_name]()
    kw = {"inner_val_mask": inner}
    pkw = {}
    if model_name == "lstm":
        kw["X_context"] = X
        pkw["X_context"] = X
    t0 = time.perf_counter()
    model.fit(X[tr], y[tr], **kw)
    fit_s = time.perf_counter() - t0
    P_val = model.predict(X[va], **pkw)
    t0 = time.perf_counter()
    P_test = model.predict(X[te], **pkw)
    infer_ms = 1000 * (time.perf_counter() - t0) / te.sum()

    # forecasting test: issue at 00:00 of every test day, predict the next 24 h
    hour = ((df["sim_time_s"] - 3600) // 3600 % 24).to_numpy()
    starts = np.where(te & (hour == 0))[0]
    starts = [s for s in starts if te[s:s + 24].all()]
    weather_cols = list(WEATHER.values())
    fc_rows, fc_pred, fc_draw = [], [], []
    from forecast_error import perturb_future
    for draw in range(N_DRAWS):
        rng = np.random.default_rng(1000 + draw)
        for s in starts:
            sl = df.iloc[s - 48: s + 24].copy()
            sl.loc[sl.index[-24:], weather_cols] = perturb_future(sl.iloc[-24:][weather_cols], rng).to_numpy()
            Xs = build_features(sl)
            target = Xs.iloc[-24:]
            P = model.predict(target, X_context=Xs) if model_name == "lstm" else model.predict(target)
            fc_rows.append(np.arange(s, s + 24))
            fc_pred.append(P)
            fc_draw.append(np.full(24, draw))
    mem_mb = (_rss_kb() - rss0) / 1024
    return {"P_val": P_val, "P_test": P_test, "fc_rows": np.concatenate(fc_rows),
            "fc_pred": np.vstack(fc_pred), "fc_draw": np.concatenate(fc_draw),
            "fit_s": fit_s, "infer_ms_per_sample": infer_ms, "peak_rss_increase_mb": mem_mb,
            "epochs": getattr(model, "epochs_trained", None)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows_int, rows_fc, rows_det, rows_cost = [], [], [], []
    ctx = get_context("spawn")
    for folder in BUILDINGS:
        bname = folder.split("_")[0]
        df, labels, X, day, cycle_day = load_building(folder)
        tr, va, te = [(labels == k).to_numpy() for k in ("train", "val", "test")]
        test_week = ((day - 365) // 28).to_numpy()[te]
        n_test_days = te.sum() / 24
        for load in available_loads(df):
            y = np.clip(df[load].to_numpy(), 0, None)
            naive = SeasonalNaive().fit(y, np.where(tr)[0])
            naive_cache = {}
            for model_name in MODELS:
                with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
                    r = ex.submit(run_one, folder, load, model_name).result()
                print(f"{bname:12s}{load:18s}{model_name:10s} fit {r['fit_s']:6.1f}s")
                rows_cost.append({"building": bname, "load": load, "model": model_name,
                                  "fit_s": r["fit_s"], "infer_ms_per_sample": r["infer_ms_per_sample"],
                                  "peak_rss_increase_mb": r["peak_rss_increase_mb"], "epochs": r["epochs"]})
                prm = calibration.fit(y[va], r["P_val"][:, 0], r["P_val"][:, 2], "asym_grp",
                                      p50_val=r["P_val"][:, 1], threshold=ACTIVE_KW)
                # interval quality, realized weather
                for cal in ("raw", "cqr"):
                    P = r["P_test"] if cal == "raw" else np.column_stack(calibration.apply(prm, *r["P_test"].T))
                    m = evaluate(y[te], *P.T, active_threshold=ACTIVE_KW)
                    rows_int.append({"building": bname, "load": load, "model": model_name, "calibration": cal, **m})
                # detection on fault-free test weeks -> false alarms
                P = np.column_stack(calibration.apply(prm, *r["P_test"].T))
                z = zscore(y[te], P[:, 0], P[:, 1], P[:, 2], W_MIN)
                for k in K_VALUES:
                    ev = detect_events(z, k, D_HOURS, G_HOURS, block_id=test_week)
                    rows_det.append({"building": bname, "load": load, "model": model_name, "k": k,
                                     "events": len(ev), "false_alarms_per_day": len(ev) / n_test_days,
                                     "hours_flagged_share": float(np.mean(np.abs(z) > k))})
                # forecasting test (synthetic weather forecast)
                rows_f = r["fc_rows"]
                Pf = np.column_stack(calibration.apply(prm, *r["fc_pred"].T))
                if "naive" not in naive_cache:
                    Pn = naive.predict_rows(rows_f)
                    naive_cache["naive"] = Pn
                    mn = evaluate(y[rows_f], *Pn.T, active_threshold=ACTIVE_KW)
                    rows_fc.append({"building": bname, "load": load, "model": "seasonal_naive", **mn,
                                    "pinball_skill": 0.0})
                Pn = naive_cache["naive"]
                mf = evaluate(y[rows_f], *Pf.T, active_threshold=ACTIVE_KW)
                skill = 1 - mf["pinball_mean"] / evaluate(y[rows_f], *Pn.T, active_threshold=ACTIVE_KW)["pinball_mean"]
                rows_fc.append({"building": bname, "load": load, "model": model_name, **mf, "pinball_skill": skill})

    stem = f"wp1_{date.today().isoformat()}"
    tables = {"interval": rows_int, "forecast": rows_fc, "detection": rows_det, "cost": rows_cost}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f"{stem}_{name}.csv", index=False)
    import lightgbm, sklearn, torch
    env = {"python": platform.python_version(), "machine": platform.machine(), "torch": torch.__version__,
           "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__}
    (OUT / f"{stem}_config.json").write_text(json.dumps({
        "env": env, "active_kw": ACTIVE_KW, "w_min": W_MIN, "k": K_VALUES, "d": D_HOURS, "g": G_HOURS,
        "forecast_draws": N_DRAWS, "inner_val_cycle_days": INNER_VAL_DAYS}, indent=1))
    print("written", OUT, stem)


if __name__ == "__main__":
    main()
