"""WP2 pipeline: cases -> locked evidence bundles -> prompts for both conditions -> (optional) LLM -> fidelity.

Base model: LightGBM (provisional, until WP1 selects a family on faulty data), with grouped CQR.
Case strata available now (fault-free data):
  - false_alarm: events detected on test weeks (k = 2, d = 3 h, g = 6 h)
  - normal: test days without events, one high-load and one low-load day per load
  - injected_fault: added once the faulty runs exist
The stratum is stored only in the manifest, never in a bundle or prompt.

Run from the repo root:
  python 07_Code/experiments/run_wp2.py            # dry run: bundles + prompts only
  python 07_Code/experiments/run_wp2.py --call     # also call the LLM (needs LLM_* env vars)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
import calibration  # noqa: E402
import fidelity  # noqa: E402
import llm_client  # noqa: E402
from detection import detect_events, zscore  # noqa: E402
from evidence import build_bundle  # noqa: E402
from features import available_loads, build_features  # noqa: E402
from models import LightGBMQR  # noqa: E402
from prompts import build_messages, relevant_dictionary  # noqa: E402
from shap_evidence import check_additivity, lightgbm_contributions, summarize  # noqa: E402
from splits import make_split_labels  # noqa: E402

DATA = REPO / "06_Data"
CTX = REPO / "07_Code" / "contexts"
OUT = REPO / "07_Code" / "wp2"
BUILDINGS = {"office_multizone_office_simple_air": "building_1",
             "residential_bestest_hydronic_heat_pump": "building_2"}
ACTIVE_KW, W_MIN = 0.5, 0.5
DET = {"k": 2.0, "d_hours": 3, "g_hours": 6, "z": "(observed - p50) / max(p90 - p10, 0.5 kW)"}
MAX_WINDOW_H = 72


def day_window(start, end, n_rows):
    """Whole days covering [start, end), at most MAX_WINDOW_H hours, as positional rows."""
    s = start - start % 24
    e = min(end + (-end) % 24, s + MAX_WINDOW_H, n_rows)
    return np.arange(s, e)


def cases_for_load(folder, alias, load, df, labels, X, rng):
    k = json.loads((DATA / folder / "knowledge.json").read_text())
    ts = k["time_series"]
    signal_cols = [c for c in ts["measurements"] if not c.startswith("weaSta_") and c in df] + \
                  [c for c in ts["applied_controls_returned_by_advance"] if c in df]
    dd = json.loads((CTX / alias / "data_dictionary.json").read_text())
    units = {c: v.get("unit") for c, v in dd["columns"].items()}

    y = np.clip(df[load].to_numpy(), 0, None)
    tr, va, te = [(labels == s).to_numpy() for s in ("train", "val", "test")]
    model = LightGBMQR().fit(X[tr], y[tr])
    Pv = model.predict(X[va])
    prm = calibration.fit(y[va], Pv[:, 0], Pv[:, 2], "asym_grp", p50_val=Pv[:, 1], threshold=ACTIVE_KW)
    P_all = np.column_stack(calibration.apply(prm, *model.predict(X).T))   # every row, for windows
    z_all = zscore(y, P_all[:, 0], P_all[:, 1], P_all[:, 2], W_MIN)
    train_means = X[tr].mean()

    test_rows = np.where(te)[0]
    week = ((df["sim_time_s"].to_numpy() - 3600) // 86400 - 365) // 28
    ev = detect_events(z_all[test_rows], DET["k"], DET["d_hours"], DET["g_hours"], block_id=week[test_rows])
    events_abs = [(test_rows[s], test_rows[e - 1] + 1) for s, e in ev]

    windows = [("false_alarm", day_window(s, e, len(df))) for s, e in events_abs]
    event_days = {r // 24 for s, e in events_abs for r in range(s, e)}
    days = sorted({r // 24 for r in test_rows if te[r - r % 24: r - r % 24 + 24].all()} - event_days)
    daily = {d: y[d * 24:(d + 1) * 24].sum() for d in days}
    active_days = [d for d in days if daily[d] > ACTIVE_KW * 24]
    if active_days:
        windows.append(("normal", np.arange(max(active_days, key=daily.get) * 24, max(active_days, key=daily.get) * 24 + 24)))
    low = [d for d in days if d not in active_days]
    if low:
        d = int(rng.choice(low))
        windows.append(("normal", np.arange(d * 24, d * 24 + 24)))

    out = []
    for stratum, rows in windows:
        contrib, base = lightgbm_contributions(model.models[1], X.iloc[rows])
        assert check_additivity(contrib, base, model.models[1].predict(X.iloc[rows]))
        rel_events = [(s - rows[0], e - rows[0]) for s, e in events_abs if s >= rows[0] and e <= rows[-1] + 1]
        # SHAP summary over the event hours if the window has events, else over the whole window
        focus = np.concatenate([np.arange(s, e) for s, e in rel_events]) if rel_events else np.arange(len(rows))
        bundle = build_bundle(building_alias=alias, load=load, df=df, rows=rows, y=y[rows], P=P_all[rows],
                              z=z_all[rows], events=rel_events,
                              shap_top=summarize(contrib.iloc[focus], X.iloc[rows].iloc[focus], train_means),
                              signal_cols=signal_cols, units=units, detection_params=DET)
        case_id = "case_" + hashlib.sha256((alias + load + str(rows[0])).encode()).hexdigest()[:8]
        out.append((case_id, stratum, bundle))
    return out


def main(call=False):
    for sub in ("bundles", "prompts", "outputs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    manifest, results = [], []
    for folder, alias in BUILDINGS.items():
        df = pd.read_csv(DATA / folder / "timeseries.csv")
        labels = make_split_labels(df["sim_time_s"])
        X = build_features(df)
        dd = json.loads((CTX / alias / "data_dictionary.json").read_text())
        bk = json.loads((CTX / alias / "building_knowledge.json").read_text())
        for load in available_loads(df):
            for case_id, stratum, bundle in cases_for_load(folder, alias, load, df, labels, X, rng):
                (OUT / "bundles" / f"{case_id}.json").write_text(json.dumps(bundle, indent=1))
                manifest.append({"case_id": case_id, "stratum": stratum, "building": alias, "load": load,
                                 "window_start": bundle["window"]["start"], "hours": bundle["window"]["hours"],
                                 "bundle_hash": bundle["bundle_hash"]})
                ddr = relevant_dictionary(dd, bundle)
                for cond, knowledge in (("shap_only", None), ("knowledge", bk)):
                    msgs = build_messages(bundle, ddr, knowledge)
                    (OUT / "prompts" / f"{case_id}_{cond}.json").write_text(json.dumps(msgs, indent=1))
                    row = {"case_id": case_id, "condition": cond, "prompt_chars": sum(len(m["content"]) for m in msgs)}
                    if call and llm_client.configured():
                        import time
                        t0 = time.perf_counter()
                        try:
                            r = llm_client.chat(msgs, max_tokens=4000)
                        except Exception as e:                      # keep going, record the failure
                            row["audit"] = json.dumps(getattr(e, "audit", []))
                            row["error"] = str(e)[:200]
                            results.append(row)
                            print(case_id, cond, "ERROR", row["error"], flush=True)
                            continue
                        row["audit"] = json.dumps(r.get("audit", []))
                        row["latency_s"] = round(time.perf_counter() - t0, 1)
                        print(case_id, cond, "ok", row["latency_s"], "s", flush=True)
                        (OUT / "outputs" / f"{case_id}_{cond}.md").write_text(r["text"])
                        row.update({"model": r["model"], **{f"usage_{k}": v for k, v in r["usage"].items()
                                                            if isinstance(v, (int, float))},
                                    **{f"fidelity_{k}": v for k, v in fidelity.check(r["text"], bundle, ddr, knowledge or {}).items()
                                       if k != "unsupported"}})
                    results.append(row)
    pd.DataFrame(manifest).to_csv(OUT / "manifest.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "runs.csv", index=False)
    m = pd.DataFrame(manifest)
    print(m.groupby(["building", "load", "stratum"]).size().to_string())
    print("prompt chars:", pd.DataFrame(results).groupby("condition")["prompt_chars"].describe()[["mean", "max"]].round(0).to_string())
    if call and not llm_client.configured():
        print("LLM_* environment variables not set: no calls made.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--call", action="store_true", help="send prompts to the configured LLM")
    main(ap.parse_args().call)
