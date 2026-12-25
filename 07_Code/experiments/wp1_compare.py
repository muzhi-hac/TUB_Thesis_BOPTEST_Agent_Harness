"""WP1 development comparison: four quantile families and four load histories on all development pairs.

Target: load of hour t. Inputs: outdoor temperature and solar of t-24..t-1, hour and scheduled occupancy
of hour t, and a load history: A none, B t-24, C t-1,2,3,24, D t-24..t-1 (agreed reference).
The LSTM reads the 24-hour sequence and therefore exists for D only.
k is the smallest value with >= 90 % alarm-free normal validation days (d=3, g=6); faults are never used.
Training and validation cycles only; no test weeks. Default hyperparameters; three seeds (linear: one).

Outputs: models.csv (one row per load, model, scheme, seed) and windows.csv (one row per 96-h window and arm).
Usage: python 07_Code/experiments/wp1_compare.py --pairs DIR [DIR ...] --out DIR
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src"), str(REPO / "07_Code" / "experiments")]
import calibration  # noqa: E402
from detection import detect_events  # noqa: E402
from features import build_features  # noqa: E402
from history_screen import ACTIVE_KW, D, G, LAGS, MIN_SPEC, TASKS, specificity, zscore  # noqa: E402
from metrics import coverage, pinball  # noqa: E402
from models import MODELS, QUANTILES, SeasonalNaive  # noqa: E402
from splits import make_split_labels  # noqa: E402

CONFIGS = [(m, s) for m in ("linear_qr", "lightgbm", "mlp") for s in "ABCD"] + [("lstm", "D")]


def score(y, P):
    active = y > ACTIVE_KW
    e = y - P[:, 1]
    return dict(mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()), cv_rmse_active=np.sqrt((e[active] ** 2).mean()) / y[active].mean(),
                pinball=np.mean([pinball(y, P[:, i], q) for i, q in enumerate(QUANTILES)]),
                coverage_active=coverage(y[active], P[active, 0], P[active, 2]))


def run(task):
    building, load, configs, pairs = task
    df = pd.read_csv(next((REPO / "06_Data").glob(building + "_*/timeseries.csv")))
    labels = make_split_labels(df.sim_time_s)
    tr, va = [np.flatnonzero(labels == s) for s in ("train", "val")]
    day = ((df.sim_time_s - 3600) // 86400 - 365).to_numpy()
    F = build_features(df)[["T_out", "solar", "hour", "occupancy"]]
    y = df[load].clip(lower=0).to_numpy()
    cases = {}
    for p in sorted(q for d in pairs for q in Path(d).glob(("R" if building == "residential" else "O") + "*") if (q / "loads.csv").exists()):
        pair = pd.read_csv(p / "loads.csv")
        ix = pd.Index(df.sim_time_s).get_indexer(pair.time)
        assert len(ix) == 96 and np.isin(ix, va).all() and (np.diff(ix) == 1).all()
        for arm in ("normal", "fault"):
            series = y.copy()
            series[ix] = pair[f"{arm}_{load}"].clip(lower=0)
            cases[p.name, arm] = ix, series

    def inputs(model, scheme, series, ix):
        """Keyword arguments for fit/predict; nothing measured in hour t."""
        if model == "lstm":                       # row t: measurements of t-1, schedule of t; the model stacks 24 rows
            table = pd.DataFrame({"load": np.roll(series, 1), "T_out": np.roll(F.T_out, 1), "solar": np.roll(F.solar, 1),
                                  "hour": F.hour.to_numpy(), "occupancy": F.occupancy.to_numpy()})
            return dict(X=table.iloc[ix], X_context=table)
        cols = {c: F[c].to_numpy()[ix] for c in ("hour", "occupancy")}
        cols |= {f"load_{k}": series[ix - k] for k in LAGS[scheme]}
        cols |= {f"{c}_{k}": F[c].to_numpy()[ix - k] for c in ("T_out", "solar") for k in range(1, 25)}
        return dict(X=pd.DataFrame(cols))

    naive = score(y[va], SeasonalNaive().fit(y, tr).predict_rows(va))
    base = dict(building=building, load=load)
    fits, windows, cyc = [dict(base, model="seasonal_naive", scheme="-", seed=0, skill=0.0, **naive)], [], day[va] // 28
    for model, scheme in configs:
        for seed in range(1 if model == "linear_qr" else 3):
            m = MODELS[model](seed=seed).fit(**inputs(model, scheme, y, tr), y=y[tr], inner_val_mask=np.isin(day[tr] % 28, (11, 12)))
            raw = m.predict(**inputs(model, scheme, y, va))
            P, _ = calibration.grouped(y[va], raw, ACTIVE_KW, cyc)
            z = zscore(y[va], P)
            for k in np.arange(0.5, 10.01, 0.25):
                spec = specificity(detect_events(z, k, D, G, block_id=cyc), day[va])
                if spec >= MIN_SPEC:
                    break
            row = dict(base, model=model, scheme=scheme, seed=seed)
            s = score(y[va], P)
            fits.append(dict(row, k=k, day_specificity=spec, skill=1 - s["pinball"] / naive["pinball"], **s))
            prm = {c: calibration.fit(y[va][cyc != c], raw[cyc != c, 0], raw[cyc != c, 2], "asym_grp",
                                      p50_val=raw[cyc != c, 1], threshold=ACTIVE_KW) for c in np.unique(cyc)}
            for (case, arm), (ix, series) in cases.items():
                Pc = np.column_stack(calibration.apply(prm[day[ix[0]] // 28], *m.predict(**inputs(model, scheme, series, ix)).T))
                ev = detect_events(zscore(series[ix], Pc), k, D, G)
                windows.append(dict(row, case=case, arm=arm, start_day=int(day[ix[0]]), first_h=min((s + D for s, _ in ev), default=np.nan),
                                    alarm_hours=sum(min(e, 72) - s for s, e in ev if s < 72)))
    return fits, windows


def detection(w):
    """Window level, any load of the building. Fault-free twins that share a date are counted once."""
    a = w.assign(alarm=w.first_h.notna(), in_fault=w.first_h <= 72).groupby(["building", "model", "scheme", "seed", "arm", "case", "start_day"])[["alarm", "in_fault"]].any().reset_index()
    out = []
    for key, g in a.groupby(["building", "model", "scheme", "seed"]):
        f, n = g[g.arm == "fault"], g[g.arm == "normal"].drop_duplicates("start_day")
        tp, fp = f.alarm.sum(), n.alarm.sum()
        out.append(dict(zip(("building", "model", "scheme", "seed"), key), faults=len(f), detected=tp, recovery_only=(f.alarm & ~f.in_fault).sum(),
                        twins=len(n), twins_with_alarm=fp, sensitivity=tp / len(f), window_specificity=1 - fp / len(n),
                        f1=2 * tp / (2 * tp + fp + len(f) - tp)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    groups = [[c for c in CONFIGS if c[0] == m] for m in ("lightgbm", "mlp", "lstm", "linear_qr")]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(run, [(b, l, g, a.pairs) for g in groups for b, l in TASKS]))
    a.out.mkdir(parents=True, exist_ok=True)
    fits = pd.DataFrame([r for f, _ in parts for r in f]).drop_duplicates(["building", "load", "model", "scheme", "seed"])
    w = pd.DataFrame([r for _, x in parts for r in x])
    det = detection(w)
    for name, t in (("models", fits), ("windows", w), ("detection", det)):
        t.to_csv(a.out / f"{name}.csv", index=False, float_format="%.4f")
    print(det.groupby(["building", "model", "scheme"])[["sensitivity", "window_specificity", "f1", "recovery_only"]].mean().round(2).to_string())
    print(fits.groupby(["model", "scheme"])[["skill", "coverage_active", "day_specificity"]].mean().round(3).to_string())
