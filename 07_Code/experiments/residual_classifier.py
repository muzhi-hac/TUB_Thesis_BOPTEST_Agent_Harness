"""Fault type from the predicted-vs-measured comparison only (multi-class classifier), with its cost.

Step 1 (fault or not) is the alarm rule of the detector. Step 2: at the alarm, a classifier names the cause or
"no_equipment_problem". Its inputs are limited to measured load, P50 and the scaled deviation z of the building's
loads over the last 24 h: no weather, schedule, temperature or equipment signal. It is compared with the LLM
conditions, which read operation data, on the same alarm events. Whole 28-day cycles are held out.
Normal hours come from validation days only, because predictions on training days would be in-sample.
Usage: python 07_Code/experiments/residual_classifier.py --pairs DIR [DIR ...] --events DIR --out DIR
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src"), str(REPO / "07_Code" / "experiments")]
import history_screen as hs  # noqa: E402
from causes import LABEL_OF, NONE  # noqa: E402
from fault_classifier import BUILDINGS, models  # noqa: E402
from features import available_loads  # noqa: E402
from wp3_events import Detector  # noqa: E402


def row_features(y, P):
    """y: 24 measured hours, P: 24 x 3 quantiles of one load, ending at the alarm hour."""
    r, z = y - P[:, 1], hs.zscore(y, P)
    return [*z[-3:], r[-3:].mean(), r.mean(), r.min(), r.max(), np.abs(z).mean(), y[-3:].mean(), P[-3:, 1].mean(), y.mean()]


def table(series, det, rows):
    """One feature row per hour in `rows`; the 24 h before each row are read."""
    need = np.unique(np.concatenate([rows - k for k in range(24)]))
    out = []
    P = {l: dict(zip(need, d.predict(series[l], need))) for l, d in det.items()}
    for r in rows:
        ix = np.arange(r - 23, r + 1)
        out.append(np.concatenate([row_features(series[l][ix], np.array([P[l][i] for i in ix])) for l in det]))
    return np.array(out)


def run(building, pairs, events):
    df = pd.read_csv(next((REPO / "06_Data").glob(building + "_*/timeseries.csv")))
    det = {l: Detector(df, l, "D") for l in available_loads(df)}
    va, day = next(iter(det.values())).va, next(iter(det.values())).day
    clean = {l: d.y for l, d in det.items()}
    X, y, cyc, part = [table(clean, det, va)], [np.full(len(va), NONE, object)], [day[va] // 28], [np.full(len(va), "normal", object)]
    for p in sorted(q for d in pairs for q in Path(d).glob(("R" if building == "residential" else "O") + "?*") if (q / "checked.json").exists()):
        pair = pd.read_csv(p / "loads.csv")
        ix = pd.Index(df.sim_time_s).get_indexer(pair.time)
        series = {l: clean[l].copy() for l in det}
        for l in det:
            series[l][ix] = pair[f"fault_{l}"].clip(lower=0)
        X.append(table(series, det, ix[2:72]))
        y.append(np.full(70, LABEL_OF[p.name[:2]], object)), cyc.append(np.full(70, day[ix[0]] // 28)), part.append(np.full(70, p.name, object))
    X, y, cyc, part = map(np.concatenate, (X, y, cyc, part))

    lab = pd.read_csv(Path(events) / "labels.csv")
    lab = lab[lab.building == BUILDINGS[building]]
    E = []
    for e in lab.event:
        t = pd.read_csv(Path(events) / e / "telemetry.csv").tail(24)
        E.append(np.concatenate([row_features(t[l].to_numpy(), t[[f"{l}.p10", f"{l}.p50", f"{l}.p90"]].to_numpy()) for l in det]))
    E, ecyc = np.array(E), lab.block.str[-2:].astype(int).to_numpy()

    hours, ev, cost = [], [], []
    for name in models(0):
        for seed in range(3 if name == "random_forest" else 1):
            pred, epred = np.empty(len(y), object), np.empty(len(lab), object)
            for c in np.unique(cyc):
                t0 = time.perf_counter()
                m = models(seed)[name].fit(X[cyc != c], y[cyc != c])
                fit_s = time.perf_counter() - t0
                pred[cyc == c] = m.predict(X[cyc == c])
                for i in np.flatnonzero(ecyc == c):       # one event at a time, as in operation
                    t0 = time.perf_counter()
                    epred[i] = m.predict(E[[i]])[0]
                    cost.append(dict(building=BUILDINGS[building], model=name, fit_s=fit_s, response_ms=1000 * (time.perf_counter() - t0)))
            fault = y != NONE
            hours.append(dict(building=BUILDINGS[building], model=name, seed=seed, macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                              fault_hours_correct=(pred[fault] == y[fault]).mean(), normal_hours_correct=(pred[~fault] == NONE).mean()))
            ev += [dict(building=BUILDINGS[building], model=name, seed=seed, event=e, source=s, label=l, cause=q, correct=q == l) for e, s, l, q in zip(lab.event, lab.source, lab.label, epred)]
    return hours, ev, cost


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with ProcessPoolExecutor(2) as pool:                    # one process per building
        parts = list(pool.map(run, BUILDINGS, [a.pairs] * 2, [a.events] * 2))
    a.out.mkdir(parents=True, exist_ok=True)
    h, e, c = [pd.DataFrame([r for p in parts for r in p[i]]) for i in range(3)]
    h.to_csv(a.out / "hours.csv", index=False, float_format="%.4f")
    e.to_csv(a.out / "events.csv", index=False)
    s = c.groupby(["building", "model"])[["fit_s", "response_ms"]].median().assign(peak_process_mb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
    s.to_csv(a.out / "cost.csv", float_format="%.3f")
    print(h.groupby(["building", "model"])[["macro_f1", "fault_hours_correct", "normal_hours_correct"]].mean().round(2).to_string())
    e["kind"] = np.where(e.source == "clean", "false alarm", "fault")
    print(e.groupby(["model", "kind"]).correct.mean().unstack().round(3).assign(all=e.groupby("model").correct.mean().round(3)).to_string())
    print(s.round(2).to_string())
    print(e.pivot_table(index="source", columns="model", values="correct").round(2).T.to_string())
