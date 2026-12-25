"""Multi-class fault classifier (reference for WP1/WP3) with whole 28-day cycles held out.

Input per hour: for every measured point the mean of the last 3 h and its difference from the usual value
(same clock hours on the previous 7 days). These are the statistics the LLM tools return. Classes: the
injected causes plus "no_equipment_problem"; class weights are balanced. A fault type simulated in one
cycle is recognised only from its other date. For comparison, the same models are scored with a random
split of hours, which puts neighbouring hours of one fault into training and test.

Normal hours: days 8-12 and 14-19 of each cycle, so that the 7-day reference never reaches test days.
Two scores: hours of the development windows, and the frozen alarm events used for the LLM conditions.
Usage: python 07_Code/experiments/fault_classifier.py --pairs DIR [DIR ...] --events DIR --out DIR
"""
import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src")]
from causes import LABEL_OF, NONE  # noqa: E402
from features import WEATHER, available_loads  # noqa: E402
from splits import make_split_labels  # noqa: E402

# actuator positions, hidden in view "no_positions" (same pattern as in the alarm tools)
POSITIONS = re.compile(r"(_y(ReaHea|Dam|OA|Coo|Ret|Hea|Fan|PumCoo|PumHea)_u|^ove(HeaPumY|Pum|Fan)_u)$")
BUILDINGS = {"office": "building_1", "residential": "building_2"}


def features(frame):
    recent = frame.rolling(3).mean()
    usual = sum(recent.shift(24 * d) for d in range(1, 8)) / 7
    return pd.concat([recent.add_suffix("|3h"), (recent - usual).add_suffix("|diff")], axis=1)


def models(seed):
    return {"random_forest": RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced_subsample", random_state=seed, n_jobs=3),
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))}


def run(task):
    building, view, pairs, events = task
    df = pd.read_csv(next((REPO / "06_Data").glob(building + "_*/timeseries.csv")))
    know = json.loads(next((REPO / "06_Data").glob(building + "_*/knowledge.json")).read_text())["time_series"]
    loads = available_loads(df)
    names = [c for c in dict.fromkeys([*WEATHER.values(), *know["measurements"], *know["applied_controls_returned_by_advance"], *loads])
             if c in df and not c.startswith("weaSta_") and df[c].notna().all() and not (view == "no_positions" and POSITIONS.search(c))]
    base, day = df[names].astype(float), ((df.sim_time_s - 3600) // 86400 - 365).to_numpy()
    split, cd = make_split_labels(df.sim_time_s).to_numpy(), day % 28
    rows = np.flatnonzero(((split == "train") & (cd >= 8)) | (split == "val"))
    X, y, cyc, part = [features(base).iloc[rows]], [np.full(len(rows), NONE, object)], [day[rows] // 28], [np.where(split[rows] == "val", "normal_val", "normal_train")]
    for p in sorted(q for d in pairs for q in Path(d).glob(("R" if building == "residential" else "O") + "?*") if (q / "checked.json").exists()):
        pair, raw = pd.read_csv(p / "loads.csv"), pd.read_csv(p / "fault.csv")
        ix = pd.Index(df.sim_time_s).get_indexer(pair.time)
        assert np.isin(split[ix], ["val"]).all() and np.array_equal(raw.time, pair.time)
        frame = base.iloc[ix[0] - 200: ix[-1] + 1].copy()
        for c in raw.columns.intersection(names):
            frame.loc[ix, c] = raw[c].to_numpy(float)
        for l in loads:
            frame.loc[ix, l] = pair[f"fault_{l}"].clip(lower=0).to_numpy()
        X.append(features(frame).loc[ix[2:72]])             # all three hours inside the intervention
        y.append(np.full(70, LABEL_OF[p.name[:2]], object)), cyc.append(np.full(70, day[ix[0]] // 28)), part.append(np.full(70, p.name, object))
    X = pd.concat(X, ignore_index=True)
    y, cyc, part = map(np.concatenate, (y, cyc, part))
    assert X.notna().all().all()

    lab = pd.read_csv(Path(events) / "labels.csv")
    lab = lab[lab.building == BUILDINGS[building]]
    E = pd.concat([features(pd.read_csv(Path(events) / e / "telemetry.csv")[names]).tail(1) for e in lab.event], ignore_index=True)
    ecyc = lab.block.str[-2:].astype(int).to_numpy()

    dev, hours, ev = part != "normal_train", [], []
    base_info = dict(building=BUILDINGS[building], view=view)
    for name in models(0):
        for seed in range(3 if name == "random_forest" else 1):
            pred, epred = np.empty(len(y), object), np.empty(len(lab), object)
            for c in np.unique(cyc[dev]):
                m = models(seed)[name].fit(X[cyc != c], y[cyc != c])
                pred[cyc == c] = m.predict(X[cyc == c])
                if (ecyc == c).any():
                    epred[ecyc == c] = m.predict(E[ecyc == c])
            rnd = np.empty(len(y), object)
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                rnd[b] = models(seed)[name].fit(X.iloc[a], y[a]).predict(X.iloc[b])
            fault = dev & (y != NONE)
            for kind, q in (("cycle held out", pred), ("random hours", rnd)):
                hours.append(dict(base_info, model=name, seed=seed, split=kind, macro_f1=f1_score(y[dev], q[dev], average="macro", labels=np.unique(y[dev]), zero_division=0),
                                  fault_hours_correct=(q[fault] == y[fault]).mean(), normal_hours_correct=(q[dev & ~fault] == NONE).mean()))
            ev += [dict(base_info, model=name, seed=seed, event=e, source=s, label=l, cause=q, correct=q == l) for e, s, l, q in zip(lab.event, lab.source, lab.label, epred)]
    return hours, ev


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(run, [(b, v, a.pairs, a.events) for b in BUILDINGS for v in ("full", "no_positions")]))
    a.out.mkdir(parents=True, exist_ok=True)
    h, e = [pd.DataFrame([r for p in parts for r in p[i]]) for i in (0, 1)]
    h.to_csv(a.out / "hours.csv", index=False, float_format="%.4f")
    e.to_csv(a.out / "events.csv", index=False)
    print(h.groupby(["building", "view", "model", "split"])[["macro_f1", "fault_hours_correct", "normal_hours_correct"]].mean().round(2).to_string())
    print(e.assign(kind=np.where(e.source == "clean", "false alarm", "fault")).groupby(["view", "model", "kind"]).correct.mean().unstack().round(2).to_string())
    print(e.groupby(["view", "model"]).correct.mean().round(3).to_string())
    print(e[e.model == "random_forest"].pivot_table(index="source", columns="view", values="correct").round(2).T.to_string())
