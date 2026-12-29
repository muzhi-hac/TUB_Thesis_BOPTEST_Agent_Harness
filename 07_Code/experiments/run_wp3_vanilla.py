"""WP3 step 1: run the vanilla agent on VALIDATION cases and log everything.

Cases (fault-free data for now): every event detected on validation weeks by the
selected model (k = 2, d = 3 h, g = 6 h), plus per load one high-load and one
low-load normal validation day. Injected-fault cases are added once the faulty
runs exist. The case stratum is stored only in the manifest.

Run from the repo root (needs LLM_* environment variables):
  python 07_Code/experiments/run_wp3_vanilla.py [--max-cases N]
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
import agent  # noqa: E402
import fidelity  # noqa: E402
from agent_tools import ToolBox  # noqa: E402
from detection import detect_events, zscore  # noqa: E402
from evidence import time_label  # noqa: E402

OUT = REPO / "07_Code" / "wp3" / "vanilla"
BUILDINGS = {"office_multizone_office_simple_air": "building_1",
             "residential_bestest_hydronic_heat_pump": "building_2"}
LOAD_WORDS = {"heating_kw": "heating load", "cooling_kw": "cooling load", "hvac_electric_kw": "HVAC electricity"}


def day_label(row):
    return time_label((row + 1) * 3600).split(" 00:00")[0]


def make_cases(tb, rng):
    cases = []
    va = (tb.labels == "val").to_numpy()
    for load in tb.loads:
        _, y, P, _, _ = tb._model(load)
        rows = np.where(va)[0]
        z = zscore(y[rows], P[rows, 0], P[rows, 1], P[rows, 2], 0.5)
        week = (rows // 24 - 365) // 28
        for s, e in detect_events(z, 2.0, 3, 6, block_id=week):
            d = rows[s] - rows[s] % 24
            cases.append(("flagged_by_detector", load, d))
        days = sorted({r - r % 24 for r in rows if va[r - r % 24: r - r % 24 + 24].all()})
        flagged = {c[2] for c in cases if c[1] == load}
        days = [d for d in days if d not in flagged]
        energy = {d: y[d:d + 24].sum() for d in days}
        active = [d for d in days if energy[d] > 12]
        if active:
            cases.append(("normal_high", load, max(active, key=energy.get)))
        low = [d for d in days if d not in active]
        if low:
            cases.append(("normal_low", load, int(rng.choice(low))))
    return cases


def task_text(alias, load, day_row):
    return (f"Building {alias}: please check the {LOAD_WORDS[load]} ('{load}') on {day_label(day_row)} "
            f"(00:00 to 23:00). Is anything unusual? Explain what you find and what the operator should check.")


def main(max_cases=None):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    manifest, rows = [], []
    for folder, alias in BUILDINGS.items():
        tb = ToolBox(folder, alias)
        for stratum, load, d in make_cases(tb, rng):
            case_id = "w3_" + hashlib.sha256(f"{alias}{load}{d}".encode()).hexdigest()[:8]
            manifest.append({"case_id": case_id, "stratum": stratum, "building": alias, "load": load,
                             "day": day_label(d)})
            if max_cases is not None and len(rows) >= max_cases:
                continue
            task = task_text(alias, load, d)
            res = agent.run(task, tb)
            tool_outputs = [e["output"] for e in res["log"] if e["type"] == "tool"]
            fid = fidelity.check(res["final"], tool_outputs, tb.dictionary, tb.knowledge) if res["final"] else {}
            calls = [(e["name"], json.dumps(e["args"], sort_keys=True)) for e in res["log"] if e["type"] == "tool"]
            rows.append({"case_id": case_id, "stop": res["stop"], "n_llm_calls": res["n_llm_calls"],
                         "n_tool_calls": res["n_tool_calls"],
                         "n_tool_errors": sum(1 for e in res["log"] if e["type"] == "tool" and not e["ok"]),
                         "n_duplicate_calls": len(calls) - len(set(calls)),
                         "tools_used": ",".join(sorted({c[0] for c in calls})),
                         "input_tokens": res["usage"]["input_tokens"], "output_tokens": res["usage"]["output_tokens"],
                         "wall_s": res["wall_s"], "fidelity": fid.get("fidelity"),
                         "n_numbers": fid.get("n_claims"), "unsupported": "; ".join(fid.get("unsupported", []))})
            (OUT / f"{case_id}.json").write_text(json.dumps({"task": task, **res}, indent=1, ensure_ascii=False))
            print(case_id, stratum, alias, load, day_label(d), res["stop"], res["n_tool_calls"], "tools",
                  f"{res['wall_s']}s", "fidelity", fid.get("fidelity"), flush=True)
    pd.DataFrame(manifest).to_csv(OUT / "manifest.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cases", type=int, default=None)
    main(ap.parse_args().max_cases)
