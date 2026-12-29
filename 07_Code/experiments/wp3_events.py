"""D1: freeze alarm events for WP2/WP3 from development data (validation blocks and dev pairs).

One event = first confirmed alarm of a building (alarms of its loads merged within 24 h).
- Pairs: the first alarm confirmed after onset in the run WITH the intervention.
- Clean events: alarms of the supplied fault-free run. The fault-free twins of the pairs repeat
  these dates and are therefore not used, to avoid counting the same false alarm twice.
Telemetry is cut at confirmation. Interventions without an alarm are listed as missed.
Detector: provisional WP1 reference (LightGBM, full 24 h history, seed 0); see history_screen.py.

Usage: python 07_Code/experiments/wp3_events.py --pairs DIR [DIR ...] [--scheme D] --out 06_Data/wp3_events/dev_v1
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import history_screen as hs  # noqa: E402
from causes import LABEL_OF  # noqa: E402
from evidence import time_label  # noqa: E402
from features import WEATHER, available_loads  # noqa: E402

REPO, KEEP_H, MERGE_H = hs.REPO, 24 * 8, 24
ALIAS = {"office": "building_1", "residential": "building_2"}
GROUPS = {"load, last 3 hours": lambda c: c in ("load_1", "load_2", "load_3"), "load, same hour yesterday": lambda c: c == "load_24",
          "load, other hours of the last day": lambda c: c.startswith("load_"), "outdoor temperature, last 24 h": lambda c: c.startswith("T_out"),
          "solar radiation, last 24 h": lambda c: c.startswith("solar"), "hour of day": lambda c: c == "hour",
          "occupancy": lambda c: c == "occupancy"}


class Detector:
    def __init__(self, df, load, scheme):
        self.scheme = scheme
        F = hs.build_features(df)[["T_out", "solar", "hour", "occupancy"]]
        F["dow"] = (df.sim_time_s - 3600) // 86400 % 7
        self.F, self.day = F, ((df.sim_time_s - 3600) // 86400 - 365).to_numpy()
        labels = hs.make_split_labels(df.sim_time_s)
        tr, self.va = [np.flatnonzero(labels == s) for s in ("train", "val")]
        self.y = df[load].clip(lower=0).to_numpy()
        self.model = hs.MODELS["lightgbm"](seed=0).fit(self.x(self.y, tr), self.y[tr])
        self.typical = self.contrib(self.y, tr).abs().mean()
        raw, cyc = self.model.predict(self.x(self.y, self.va)), self.day[self.va] // 28
        self.prm = {c: hs.calibration.fit(self.y[self.va][cyc != c], raw[cyc != c, 0], raw[cyc != c, 2], "asym_grp",
                                          p50_val=raw[cyc != c, 1], threshold=hs.ACTIVE_KW) for c in np.unique(cyc)}
        z = hs.zscore(self.y[self.va], self.predict(self.y, self.va))
        for k in np.arange(0.5, 10.01, 0.25):
            self.k, self.spec = float(k), hs.specificity(hs.detect_events(z, k, hs.D, hs.G, block_id=cyc), self.day[self.va])
            if self.spec >= hs.MIN_SPEC:
                break

    def x(self, series, ix):
        cols = {c: self.F[c].to_numpy()[ix] for c in ("hour", "occupancy")}
        cols |= {f"load_{k}": series[ix - k] for k in hs.LAGS[self.scheme]}
        cols |= {f"{c}_{k}": self.F[c].to_numpy()[ix - k] for c in ("T_out", "solar") for k in range(1, 25)}
        return pd.DataFrame(cols)

    def predict(self, series, ix):
        raw = self.model.predict(self.x(series, ix))
        out = np.empty_like(raw)
        for c in np.unique(self.day[ix] // 28):
            m = self.day[ix] // 28 == c
            out[m] = np.column_stack(hs.calibration.apply(self.prm[c], *raw[m].T))
        return out

    def alarms(self, series, ix):
        ev = hs.detect_events(hs.zscore(series[ix], self.predict(series, ix)), self.k, hs.D, hs.G, block_id=self.day[ix] // 28)
        return [int(ix[s + hs.D - 1]) for s, _ in ev]            # row in which the alarm is confirmed

    def contrib(self, series, ix):
        X = self.x(series, ix)
        raw = pd.DataFrame(self.model.models[1].booster_.predict(X, pred_contrib=True)[:, :-1], columns=X.columns)
        out, left = {}, list(X.columns)
        for name, rule in GROUPS.items():
            hit = [c for c in left if rule(c)]
            left = [c for c in left if c not in hit]
            if hit:
                out[name] = raw[hit].sum(axis=1)
        assert not left
        return pd.DataFrame(out)


def freeze(out, df, det, series, frame, building, cutoff, trigger, block, source):
    rows = np.arange(cutoff - KEEP_H + 1, cutoff + 1)
    knowledge = json.loads(next((REPO / "06_Data").glob(building + "_*/knowledge.json")).read_text())["time_series"]
    names = [c for c in [*WEATHER.values(), *knowledge["schedules"], *knowledge["measurements"],
                         *knowledge["applied_controls_returned_by_advance"]] if c in frame and not c.startswith("weaSta_")]
    tele = frame.loc[rows, ["sim_time_s", *dict.fromkeys(names)]].reset_index(drop=True)
    labels = hs.make_split_labels(df.sim_time_s).to_numpy()[rows]
    for load, d in det.items():
        tele[load] = series[load][rows]
        P = np.full((len(rows), 3), np.nan)
        ok = (np.arange(len(rows)) >= len(rows) - 24) & (labels != "train")
        P[ok] = d.predict(series[load], rows[ok])
        for i, q in enumerate(("p10", "p50", "p90")):
            tele[f"{load}.{q}"] = P[:, i]
    tele = tele.dropna(axis=1, how="all").round(6)
    info = dict(building=ALIAS[building], trigger_load=trigger, alarm_confirmed=time_label(df.sim_time_s[cutoff]),
                cutoff_s=int(df.sim_time_s[cutoff]), hour=int(det[trigger].F.hour[cutoff]), detector=dict(
                    scheme=det[trigger].scheme, k=det[trigger].k, d=hs.D, g=hs.G))
    text = tele.to_csv(index=False)
    eid = hashlib.sha256((json.dumps(info, sort_keys=True) + text).encode()).hexdigest()[:12]
    path = out / eid
    path.mkdir()
    (path / "telemetry.csv").write_text(text)
    (path / "event.json").write_text(json.dumps(info, indent=1))
    recent = np.arange(cutoff - hs.D + 1, cutoff + 1)
    c = det[trigger].contrib(series[trigger], recent).mean()
    order = c.abs().sort_values(ascending=False).index
    (path / "shap.json").write_text(json.dumps([dict(driver=n, contribution_kw=round(float(c[n]), 3), direction="raises" if c[n] > 0 else "lowers",
                                                     typical_size_kw=round(float(det[trigger].typical[n]), 3)) for n in order], indent=1))
    return dict(event=eid, building=ALIAS[building], block=f"{ALIAS[building]}-c{block:02d}", source=source,
                label=LABEL_OF[source if source == "clean" else source[:2]], trigger_load=trigger, alarm=info["alarm_confirmed"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, nargs="+", required=True)
    ap.add_argument("--scheme", default="D", choices=["A", "B", "C", "D"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True)                                       # refuse to overwrite
    rows, missed, rules = [], [], []
    for building in ALIAS:
        df = pd.read_csv(next((REPO / "06_Data").glob(building + "_*/timeseries.csv")))
        loads = available_loads(df)
        with ThreadPoolExecutor(3) as pool:
            det = dict(zip(loads, pool.map(lambda l: Detector(df, l, a.scheme), loads)))
        rules += [dict(building=ALIAS[building], load=l, scheme=a.scheme, k=d.k, day_specificity=d.spec) for l, d in det.items()]
        clean = {l: d.y for l, d in det.items()}
        va, day = det[loads[0]].va, det[loads[0]].day
        hits = sorted((r, l) for l, d in det.items() for r in d.alarms(clean[l], va))
        last = -10**9
        for r, l in hits:
            if r - last >= MERGE_H:
                rows.append(freeze(a.out, df, det, clean, df, building, r, l, int(day[r] // 28), "clean"))
                rows[-1].update(onset_h=np.nan, also_in_clean_run=np.nan)
                last = r
        for p in sorted(q for d in a.pairs for q in d.glob(("R" if building == "residential" else "O") + "?*") if (q / "checked.json").exists()):
            pair, raw = pd.read_csv(p / "loads.csv"), pd.read_csv(p / "fault.csv")
            ix = pd.Index(df.sim_time_s).get_indexer(pair.time)
            assert len(ix) == 96 and np.isin(ix, va).all() and np.array_equal(raw.time, pair.time)
            series, frame = {}, df.copy()
            for l in loads:
                series[l] = clean[l].copy()
                series[l][ix] = pair[f"fault_{l}"].clip(lower=0)
            for c in raw.columns.intersection(frame.columns):
                frame[c] = frame[c].astype(float)
                frame.loc[ix, c] = raw[c].to_numpy()
            found = sorted((r, l) for l, d in det.items() for r in d.alarms(series[l], ix))
            if not found:
                missed.append(p.name)
                continue
            r, l = found[0]
            rows.append(freeze(a.out, df, det, series, frame, building, r, l, int(day[r] // 28), p.name))
            rows[-1].update(onset_h=int(r - ix[0] + 1), also_in_clean_run=any(abs(r - q) <= 3 for q, _ in hits))
    t = pd.DataFrame(rows)
    t.insert(0, "split", "dev")
    t.to_csv(a.out / "labels.csv", index=False)
    pd.DataFrame(rules).to_csv(a.out / "detector.csv", index=False)
    print(t.drop(columns="split").to_string(), "\nmissed interventions:", missed)
    print(pd.DataFrame(rules).round(3).to_string())


if __name__ == "__main__":
    main()
