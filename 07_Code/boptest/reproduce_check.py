"""Reproduction check: can a local BOPTEST (1.0.0-dev) reproduce the chair's runs?

Settings from knowledge.json["run"]: step 3600 s, embedded baseline controller (no inputs),
constant electricity price, no forecast uncertainty, start 0, requested warm-up 7 days.

Check A ("from the start"): start_time 0, same requested warm-up, N_A hours; compare row by row with
          the chair's timeseries.csv (each /advance returns the state at the END of the step).
Check B ("mid-year start"): start inside year 2 with a 7-day warm-up, N_B hours; this is how fault
          windows will be simulated, so it tests whether a warm-up reproduces the state of the chair's
          continuous two-year run.

Loads are recomputed from the measurements with the formulas in knowledge.json["time_series"]["loads"].

Run (BOPTEST running locally on port 8000):
  python 07_Code/boptest/reproduce_check.py residential   (or office)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "http://127.0.0.1:8000"
REPO = Path(__file__).resolve().parents[2]
CASES = {"residential": ("bestest_hydronic_heat_pump", "residential_bestest_hydronic_heat_pump"),
         "office": ("multizone_office_simple_air", "office_multizone_office_simple_air")}
N_A, N_B = 24 * 28, 24 * 7
B_START_DAY = 365 + 14                      # Jan 15 of year 2 (a validation window)


def payload(r):
    r.raise_for_status()
    j = r.json()
    if isinstance(j, dict) and "payload" in j:
        if j.get("status", 200) != 200:
            raise RuntimeError(j.get("message"))
        return j["payload"]
    return j


def compute_loads(df, k):
    ts = k["time_series"]
    out = pd.DataFrame(index=df.index)
    for name, spec in ts["loads"].items():
        if not spec:
            continue
        if "watts" in spec:
            out[name] = df[spec["watts"]].sum(axis=1) / 1000
        else:
            rho, cp = ts["water_density_kg_m3"], ts["water_specific_heat_j_kg_k"]
            out[name] = rho * cp * df[spec["flow"]] * (df[spec["hot"]] - df[spec["cold"]]) / 1000
    return out


def simulate(testcase, start_time, warmup, n_steps):
    tid = requests.post(f"{URL}/testcases/{testcase}/select", timeout=600).json()["testid"]
    try:
        payload(requests.put(f"{URL}/scenario/{tid}", json={"electricity_price": "constant"}, timeout=600))
        payload(requests.put(f"{URL}/step/{tid}", json={"step": 3600}, timeout=60))
        init = payload(requests.put(f"{URL}/initialize/{tid}",
                                    json={"start_time": start_time, "warmup_period": warmup}, timeout=3600))
        rows, t0 = [], time.perf_counter()
        for i in range(n_steps):
            y = payload(requests.post(f"{URL}/advance/{tid}", json={}, timeout=600))
            rows.append(y)
            if i % 168 == 0:
                print(f"  step {i}/{n_steps}  sim time {y.get('time')}  {time.perf_counter() - t0:.0f}s", flush=True)
        return pd.DataFrame(rows), init
    finally:
        requests.put(f"{URL}/stop/{tid}", timeout=60)


def compare(sim, ref, k, label):
    sim = sim.copy()
    sim.index = (sim["time"].round().astype(int))
    ref = ref.set_index("sim_time_s")
    common_t = sim.index.intersection(ref.index)
    sim, ref = sim.loc[common_t], ref.loc[common_t]
    loads = compute_loads(sim, k)
    rows = []
    for col in list(loads.columns) + [c for c in sim.columns if c in ref.columns and c != "time"]:
        a = (loads[col] if col in loads else sim[col]).astype(float).to_numpy()
        b = ref[col].astype(float).to_numpy()
        if np.isnan(b).all():
            continue
        d = np.abs(a - b)
        corr = np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
        rows.append({"check": label, "column": col, "max_abs_diff": float(np.nanmax(d)),
                     "mean_abs_diff": float(np.nanmean(d)), "ref_mean_abs": float(np.nanmean(np.abs(b))),
                     "corr": corr})
    return pd.DataFrame(rows), len(common_t)


def main(which):
    testcase, folder = CASES[which]
    data = REPO / "06_Data" / folder
    k = json.loads((data / "knowledge.json").read_text())
    ref = pd.read_csv(data / "timeseries.csv")
    out_dir = REPO / "07_Code" / "boptest" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    print("check A: start 0", flush=True)
    t = time.perf_counter()
    simA, initA = simulate(testcase, 0, k["run"]["warmup_s"], N_A)
    print(f"  done in {time.perf_counter() - t:.0f}s; first returned time {simA['time'].iloc[0]}", flush=True)
    rA, nA = compare(simA, ref, k, "A_from_start")
    results.append(rA)
    print("check B: mid-year start with 7-day warm-up", flush=True)
    t = time.perf_counter()
    simB, _ = simulate(testcase, B_START_DAY * 86400, 7 * 86400, N_B)
    print(f"  done in {time.perf_counter() - t:.0f}s", flush=True)
    rB, nB = compare(simB, ref, k, "B_midyear_warmup")
    results.append(rB)
    res = pd.concat(results)
    res.to_csv(out_dir / f"reproduce_{which}.csv", index=False)
    simA.to_csv(out_dir / f"sim_A_{which}.csv", index=False)
    simB.to_csv(out_dir / f"sim_B_{which}.csv", index=False)
    print(f"rows compared: A {nA}, B {nB}")
    key = res[res.column.isin(list(compute_loads(simA.head(1), k).columns) + ["reaTZon_y", "outdoor_temperature_c",
                                                                             "weaSta_reaWeaTDryBul_y"])]
    print(key.round(4).to_string(index=False))
    print("worst columns by relative mean diff:")
    res["rel"] = res.mean_abs_diff / (res.ref_mean_abs + 1e-9)
    print(res.sort_values("rel", ascending=False).head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "residential")
