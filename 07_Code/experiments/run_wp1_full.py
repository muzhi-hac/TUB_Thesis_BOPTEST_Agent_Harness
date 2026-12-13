"""WP1 full comparison: equal tuning budget, 3 seeds, BOPTEST forecast error,
detection with (provisional) synthetic faults, k/d/g tuned on validation, model selection.

Protocol
- Tuning: every family gets the same budget of N_CONFIGS configurations (config 0 = default),
  fitted on training hours except the last two training days of each cycle (inner validation)
  and ranked by mean pinball loss on those inner days. The real validation set is not used.
- Final models: best configuration, seeds 0..N_SEEDS-1, fitted on all training hours
  (neural models early-stop on the inner days).
- Calibration: grouped asymmetric CQR fitted on the FAULT-FREE validation run.
- Forecasting test: issue at 00:00 of every validation and test day, next 24 h, weather replaced by
  BOPTEST-style forecasts (level "medium"); pinball skill vs. Seasonal-Naive.
- Detection: synthetic faults (synthetic_faults.py) injected into validation and test windows;
  k, d, g chosen on validation (max event F1 with <= FA_LIMIT false alarms per day), then applied to test.
- Selection (proposal): among families whose validation false alarms stay <= FA_LIMIT per day for
  every load, the best mean validation pinball skill; ties (< 0.01) broken by mean validation event F1.

Full synthetic benchmark only: python 07_Code/experiments/run_wp1_full.py --include-test
"""
import itertools
import json
import platform
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "07_Code" / "src"
sys.path.insert(0, str(SRC))
import calibration  # noqa: E402
from detection import detect_events, match_events, zscore  # noqa: E402
from features import WEATHER, available_loads, build_features  # noqa: E402
from metrics import evaluate  # noqa: E402
from models import MODELS, SeasonalNaive  # noqa: E402
from splits import make_split_labels  # noqa: E402
import synthetic_faults as sf  # noqa: E402

DATA = REPO / "06_Data"
OUT = REPO / "07_Code" / "experiments" / "results"
BUILDINGS = ["office_multizone_office_simple_air", "residential_bestest_hydronic_heat_pump"]
ACTIVE_KW, W_MIN = 0.5, 0.5
N_CONFIGS, N_SEEDS = 8, 3
FA_LIMIT = 0.1                      # false alarms per day
FORECAST_LEVEL = "medium"
INNER_VAL_DAYS = (11, 12)
GRID = {"k": (1.5, 2.0, 2.5, 3.0, 4.0), "d": (1, 2, 3, 6), "g": (0, 3, 6, 12)}
DEFAULT_KDG = (3.0, 3, 6)
SEARCH = {
    "linear_qr": {"alpha": [0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]},
    "lightgbm": {"n_estimators": [200, 400, 800], "learning_rate": [0.02, 0.05, 0.1],
                 "num_leaves": [15, 31, 63], "min_child_samples": [10, 20, 50]},
    "mlp": {"hidden": [32, 64, 128], "n_layers": [1, 2, 3], "lr": [3e-4, 1e-3, 3e-3], "weight_decay": [0.0, 1e-4, 1e-3]},
    "lstm": {"hidden": [16, 32, 64], "lr": [3e-4, 1e-3, 3e-3], "weight_decay": [0.0, 1e-4]},
}


def configs_for(family):
    """Config 0 = defaults ({}), then N_CONFIGS-1 distinct random grid points (fixed seed per family)."""
    space = SEARCH[family]
    grid = [dict(zip(space, v)) for v in itertools.product(*space.values())]
    grid = [c for c in grid if any(getattr(MODELS[family], k) != v for k, v in c.items())]
    rng = np.random.default_rng(42)
    picks = rng.choice(len(grid), size=min(N_CONFIGS - 1, len(grid)), replace=False)
    out = [{}] + [grid[i] for i in picks]
    return out[:N_CONFIGS]


def _rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (r / 1024 if platform.system() == "Darwin" else r) / 1024


def load_building(folder):
    df = pd.read_csv(DATA / folder / "timeseries.csv")
    labels = make_split_labels(df["sim_time_s"])
    X = build_features(df)
    y2_day = ((df["sim_time_s"] - 3600) // 86400 - 365).to_numpy()
    hour = ((df["sim_time_s"] - 3600) // 3600 % 24).to_numpy()
    return df, labels, X, y2_day, hour


def _predict(model, family, X_part, X_ctx):
    return model.predict(X_part, X_context=X_ctx) if family == "lstm" else model.predict(X_part)


def _fit(model, family, X_part, y_part, inner, X_ctx):
    kw = {"inner_val_mask": inner}
    if family == "lstm":
        kw["X_context"] = X_ctx
    model.fit(X_part, y_part, **kw)


def forecast_days(model, family, df, starts, seed):
    from forecast_error import perturb_future
    rng = np.random.default_rng(10_000 + seed)
    cols = list(WEATHER.values())
    rows, preds = [], []
    for s in starts:
        sl = df.iloc[s - 48: s + 24].copy()
        sl.loc[sl.index[-24:], cols] = perturb_future(sl.iloc[-24:][cols], rng, FORECAST_LEVEL).to_numpy()
        Xs = build_features(sl)
        preds.append(_predict(model, family, Xs.iloc[-24:], Xs))
        rows.append(np.arange(s, s + 24))
    return np.concatenate(rows), np.vstack(preds)


def run_task(folder, load, family):
    """Fresh process: tuning, then N_SEEDS final fits with predictions."""
    sys.path.insert(0, str(SRC))
    df, labels, X, y2_day, hour = load_building(folder)
    y = np.clip(df[load].to_numpy(), 0, None)
    tr, va, te = [(labels == s).to_numpy() for s in ("train", "val", "test")]
    cyc = np.where(y2_day >= 0, y2_day % 28, -1)
    inner_rows = tr & np.isin(cyc, INNER_VAL_DAYS)
    fit_rows = tr & ~inner_rows
    rss0 = _rss_mb()

    # ---- tuning (equal budget) ----
    tuning = []
    for i, cfg in enumerate(configs_for(family)):
        m = MODELS[family](seed=0, **cfg)
        t0 = time.perf_counter()
        _fit(m, family, X[fit_rows], y[fit_rows], np.zeros(fit_rows.sum(), bool) if family in ("linear_qr", "lightgbm")
             else np.isin(cyc[fit_rows], (10,)), X)
        P = _predict(m, family, X[inner_rows], X)
        score = evaluate(y[inner_rows], *P.T, active_threshold=ACTIVE_KW)["pinball_mean"]
        tuning.append({"config_id": i, "config": json.dumps(cfg), "inner_pinball": score,
                       "fit_s": time.perf_counter() - t0})
    best = min(tuning, key=lambda r: r["inner_pinball"])
    best_cfg = json.loads(best["config"])

    # ---- final fits ----
    hours0 = np.where(hour == 0)[0]
    val_starts = [s for s in hours0 if va[s:s + 24].all()]
    test_starts = [s for s in hours0 if te[s:s + 24].all()]
    seeds = []
    for seed in range(N_SEEDS):
        m = MODELS[family](seed=seed, **best_cfg)
        t0 = time.perf_counter()
        _fit(m, family, X[tr], y[tr], inner_rows[tr], X)
        fit_s = time.perf_counter() - t0
        P_val = _predict(m, family, X[va], X)
        t0 = time.perf_counter()
        P_test = _predict(m, family, X[te], X)
        infer_ms = 1000 * (time.perf_counter() - t0) / te.sum()
        fv_rows, fv = forecast_days(m, family, df, val_starts, seed)
        ft_rows, ft = forecast_days(m, family, df, test_starts, seed + 100)
        seeds.append({"seed": seed, "P_val": P_val, "P_test": P_test, "fit_s": fit_s, "infer_ms": infer_ms,
                      "fv_rows": fv_rows, "fv": fv, "ft_rows": ft_rows, "ft": ft,
                      "epochs": getattr(m, "epochs_trained", None)})
    return {"tuning": tuning, "best_config": best_cfg, "seeds": seeds, "peak_rss_increase_mb": _rss_mb() - rss0}


def runs(z, block):
    """(start, end) runs of True in a boolean mask (not crossing blocks)."""
    out, i, n = [], 0, len(z)
    while i < n:
        if z[i]:
            j = i
            while j + 1 < n and z[j + 1] and block[j + 1] == block[i]:
                j += 1
            out.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return out


def detection_scores(z, block, true_windows, n_days, k, d, g):
    ev = detect_events(z, k, d, g, block_id=block)
    m = match_events(ev, true_windows, tolerance_after=24, block_id=block, duration=d)
    m["false_alarms_per_day"] = m["false_alarms"] / n_days
    m["events"] = len(ev)
    return m


def tune_kdg(z, block, windows, n_days, clean_z):
    best, best_key = None, None
    for k, d, g in itertools.product(GRID["k"], GRID["d"], GRID["g"]):
        m = detection_scores(z, block, windows, n_days, k, d, g)
        fa = len(detect_events(clean_z, k, d, g, block_id=block)) / n_days
        if fa > FA_LIMIT:
            continue
        f1 = 0.0 if np.isnan(m["f1"]) else m["f1"]
        key = (f1, -fa, k)          # prefer F1, then fewer FA, then stricter k
        if best_key is None or key > best_key:
            best, best_key = (k, d, g), key
    if best is None:
        raise ValueError("No feasible operating point: clean false alarm limit exceeded")
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    meta = {}
    for folder in BUILDINGS:
        df, labels, X, y2_day, hour = load_building(folder)
        meta[folder] = (df, labels, y2_day, hour)
        for load in available_loads(df.loc[labels == "train"]):
            for family in MODELS:
                tasks.append((folder, load, family))
    ctx = get_context("spawn")
    results = {}
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {ex.submit(run_task, *t): t for t in tasks}
        for f in futs:
            t = futs[f]
            results[t] = f.result()
            print(f"{time.time() - t_start:6.0f}s done {t[0].split('_')[0]:12s} {t[1]:17s} {t[2]}", flush=True)

    rows_tune, rows_int, rows_fc, rows_det, rows_cost = [], [], [], [], []
    for (folder, load, family), r in results.items():
        bname = folder.split("_")[0]
        df, labels, y2_day, hour = meta[folder]
        y = np.clip(df[load].to_numpy(), 0, None)
        tr, va, te = [(labels == s).to_numpy() for s in ("train", "val", "test")]
        for tr_row in r["tuning"]:
            rows_tune.append({"building": bname, "load": load, "model": family, **tr_row})
        naive = SeasonalNaive().fit(y, np.where(tr)[0])
        # synthetic faults (provisional)
        act = y[tr][y[tr] > ACTIVE_KW]
        scale_ref = float(np.quantile(act, 0.95)) if len(act) else 0.0
        y_f = sf.inject(y, hour, bname, load, y2_day, scale_ref, capacity=float(y[tr].max()))
        win = sf.fault_windows(bname, load, y2_day)
        blocks = (y2_day // 28)
        for s in r["seeds"]:
            Pv, prm = calibration.grouped(y[va], s["P_val"], ACTIVE_KW, blocks[va])
            Fv, fc_prm = calibration.grouped(y[s["fv_rows"]], s["fv"], ACTIVE_KW, blocks[s["fv_rows"]])
            Ft = np.column_stack(calibration.apply(fc_prm, *s["ft"].T))
            Pt = np.column_stack(calibration.apply(prm, *s["P_test"].T))
            for cal, P in (("raw", s["P_test"]), ("cqr", Pt)):
                rows_int.append({"building": bname, "load": load, "model": family, "seed": s["seed"],
                                 "calibration": cal, **evaluate(y[te], *P.T, active_threshold=ACTIVE_KW)})
            for split, rws, Pf in (("val", s["fv_rows"], Fv), ("test", s["ft_rows"], Ft)):
                mf = evaluate(y[rws], *Pf.T, active_threshold=ACTIVE_KW)
                mn = evaluate(y[rws], *naive.predict_rows(rws).T, active_threshold=ACTIVE_KW)
                rows_fc.append({"building": bname, "load": load, "model": family, "seed": s["seed"], "split": split,
                                **mf, "naive_pinball": mn["pinball_mean"],
                                "pinball_skill": 1 - mf["pinball_mean"] / mn["pinball_mean"]})
            # detection: tune k, d, g on faulty validation, apply to faulty test
            det = {}
            for split, mask, P in (("val", va, Pv), ("test", te, Pt)):
                z = zscore(y_f[mask], P[:, 0], P[:, 1], P[:, 2], W_MIN)
                truth = []
                for _, wmask in win[split]:
                    truth += runs(wmask[mask], blocks[mask])
                det[split] = (z, blocks[mask], truth, mask.sum() / 24)
            clean = {"val": zscore(y[va], *Pv.T, W_MIN), "test": zscore(y[te], *Pt.T, W_MIN)}
            kdg = tune_kdg(*det["val"], clean["val"]) if det["val"][2] else DEFAULT_KDG
            for split in ("val", "test"):
                m = detection_scores(*det[split], *kdg)
                m["clean_fa_day"] = len(detect_events(clean[split], *kdg, block_id=det[split][1])) / det[split][3]
                m["calibration_realized"] = json.dumps(prm)
                m["calibration_forecast"] = json.dumps(fc_prm)
                rows_det.append({"building": bname, "load": load, "model": family, "seed": s["seed"], "split": split,
                                 "k": kdg[0], "d": kdg[1], "g": kdg[2], "n_faults": len(det[split][2]), **m})
            rows_cost.append({"building": bname, "load": load, "model": family, "seed": s["seed"],
                              "fit_s": s["fit_s"], "infer_ms_per_sample": s["infer_ms"],
                              "peak_rss_increase_mb": r["peak_rss_increase_mb"], "epochs": s["epochs"],
                              "best_config": json.dumps(r["best_config"])})

    stem = "wp1full_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    tables = {"tuning": rows_tune, "interval": rows_int, "forecast": rows_fc, "detection": rows_det, "cost": rows_cost}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f"{stem}_{name}.csv", index=False)

    # ---- model selection on validation ----
    fc = pd.DataFrame(rows_fc)
    dt = pd.DataFrame(rows_det)
    skill = fc[fc.split == "val"].groupby(["model", "building", "load"]).pinball_skill.mean().groupby("model").mean()
    fa = dt[dt.split == "val"].groupby(["model", "building", "load"]).clean_fa_day.mean().groupby("model").max()
    f1 = dt[(dt.split == "val") & (dt.n_faults > 0)].groupby(["model", "building", "load"]).f1.mean().groupby("model").mean()
    sel = pd.DataFrame({"val_mean_skill": skill, "val_max_fa_per_day": fa, "val_mean_f1": f1})
    sel["eligible"] = sel.val_max_fa_per_day <= FA_LIMIT
    elig = sel[sel.eligible].sort_values("val_mean_skill", ascending=False)
    chosen = None
    if len(elig):
        top = elig.iloc[0]
        close = elig[elig.val_mean_skill > top.val_mean_skill - 0.01]
        chosen = close.val_mean_f1.fillna(0).idxmax()
    sel["selected"] = sel.index == chosen
    sel.to_csv(OUT / f"{stem}_selection.csv")
    import lightgbm, sklearn, torch
    (OUT / f"{stem}_config.json").write_text(json.dumps({
        "env": {"python": platform.python_version(), "machine": platform.machine(), "torch": torch.__version__,
                "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__},
        "n_configs": N_CONFIGS, "n_seeds": N_SEEDS, "search": SEARCH, "fa_limit": FA_LIMIT,
        "forecast_level": FORECAST_LEVEL, "kdg_grid": GRID, "active_kw": ACTIVE_KW, "w_min": W_MIN,
        "synthetic_faults": sf.FAULTS, "selected": chosen}, indent=1, default=str))
    print(sel.round(3).to_string())
    print("selected:", chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic benchmark including test weeks")
    parser.add_argument("--include-test", action="store_true")
    if not parser.parse_args().include_test:
        parser.error("For development use wp1_dev.py; full evaluation requires --include-test")
    main()
