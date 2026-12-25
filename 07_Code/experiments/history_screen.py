"""Development-only screen: which load history should the WP1 detector see?

Target: load of hour t. Every scheme gets outdoor temperature and solar of t-24..t-1 plus
hour and occupancy (schedule) of hour t. Only the load history changes:
A none, B t-24, C t-1,2,3,24, D t-24..t-1 (agreed reference).
D_dow adds day of week; D_now adds the measured weather of hour t (end-of-hour estimate).

Uses training and validation blocks plus the eight development fault pairs. No test weeks.
k is the smallest value with >= 90 % alarm-free normal validation days (d=3, g=6); faults
are not used to choose it. Default hyperparameters, three seeds.
The 24 h before each pair come from the supplied fault-free run (not logged in the pairs).

Usage: python 07_Code/experiments/history_screen.py --pairs DIR --out DIR
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
import calibration  # noqa: E402
from detection import detect_events  # noqa: E402
from features import build_features  # noqa: E402
from models import MODELS  # noqa: E402
from splits import make_split_labels  # noqa: E402

ACTIVE_KW, W_MIN, D, G, MIN_SPEC = 0.5, 0.5, 3, 6, 0.90
LAGS = {"A": [], "B": [24], "C": [1, 2, 3, 24], "D": range(1, 25), "D_dow": range(1, 25), "D_now": range(1, 25)}
TASKS = [("residential", "heating_kw"), ("residential", "hvac_electric_kw"), ("office", "heating_kw"),
         ("office", "cooling_kw"), ("office", "hvac_electric_kw")]


def zscore(y, P):
    return (y - P[:, 1]) / np.maximum(P[:, 2] - P[:, 0], W_MIN)


def specificity(events, days):
    return 1 - len({days[s + D - 1] for s, _ in events}) / len(np.unique(days))


def run(task):
    building, load, pairs = task
    df = pd.read_csv(next((REPO / "06_Data").glob(building + "_*/timeseries.csv")))
    labels = make_split_labels(df.sim_time_s)
    tr, va = [np.flatnonzero(labels == s) for s in ("train", "val")]
    day = ((df.sim_time_s - 3600) // 86400 - 365).to_numpy()
    F = build_features(df)[["T_out", "solar", "hour", "occupancy"]]
    F["dow"] = (df.sim_time_s - 3600) // 86400 % 7
    y = df[load].clip(lower=0).to_numpy()
    cases = {}
    for p in sorted(Path(pairs).glob(("R" if building == "residential" else "O") + "?")):
        pair = pd.read_csv(p / "loads.csv")
        ix = pd.Index(df.sim_time_s).get_indexer(pair.time)
        assert len(ix) == 96 and np.isin(ix, va).all() and (np.diff(ix) == 1).all()
        for arm in ("normal", "fault"):
            series = y.copy()
            series[ix] = pair[f"{arm}_{load}"].clip(lower=0)
            cases[p.name, arm] = ix, series

    def inputs(scheme, series, ix):
        now = ["hour", "occupancy"] + {"D_dow": ["dow"], "D_now": ["T_out", "solar"]}.get(scheme, [])
        cols = {c: F[c].to_numpy()[ix] for c in now}
        cols |= {f"load_{k}": series[ix - k] for k in LAGS[scheme]}
        cols |= {f"{c}_{k}": F[c].to_numpy()[ix - k] for c in ("T_out", "solar") for k in range(1, 25)}
        return pd.DataFrame(cols)

    rows = []
    for family, seeds in (("lightgbm", 3), ("mlp", 3)):
        for scheme in LAGS:
            for seed in range(seeds):
                m = MODELS[family](seed=seed).fit(inputs(scheme, y, tr), y[tr], inner_val_mask=np.isin(day[tr] % 28, (11, 12)))
                raw = m.predict(inputs(scheme, y, va))
                cyc = day[va] // 28
                P, _ = calibration.grouped(y[va], raw, ACTIVE_KW, cyc)
                prm = {c: calibration.fit(y[va][cyc != c], raw[cyc != c, 0], raw[cyc != c, 2], "asym_grp",
                                          p50_val=raw[cyc != c, 1], threshold=ACTIVE_KW) for c in np.unique(cyc)}
                z = zscore(y[va], P)
                for k in np.arange(0.5, 10.01, 0.25):
                    spec = specificity(detect_events(z, k, D, G, block_id=cyc), day[va])
                    if spec >= MIN_SPEC:
                        break

                for (case, arm), (ix, series) in cases.items():
                    Pc = m.predict(inputs(scheme, series, ix))
                    Pc = np.column_stack(calibration.apply(prm[day[ix[0]] // 28], *Pc.T))
                    ev = detect_events(zscore(series[ix], Pc), k, D, G)
                    conf = [s + D for s, _ in ev]
                    rows.append(dict(building=building, load=load, model=family, scheme=scheme, seed=seed, k=k,
                                     day_specificity=spec, mae_normal_kw=np.abs(y[va] - P[:, 1]).mean(), case=case, arm=arm,
                                     alarm_in_fault=any(c <= 72 for c in conf),
                                     recovery_only=bool(conf) and min(conf) > 72,
                                     first_h=min(conf, default=np.nan),
                                     alarm_hours_in_fault=sum(min(e, 72) - s for s, e in ev if s < 72)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        t = pd.DataFrame([r for part in pool.map(run, [(*x, a.pairs) for x in TASKS]) for r in part])
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "history_screen.csv", index=False, float_format="%.4f")
