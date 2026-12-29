"""WP3: compare vanilla / H1 / H2 / All on VALIDATION cases (design phase, debugging only).

Cases
- the 19 vanilla validation cases (detector-flagged days of fault-free data = false alarms, normal days),
  minus any day that falls into a synthetic-fault window,
- 8 synthetic-fault cases: the first day of every validation fault window (synthetic_faults.py), so that
  over-correction (real faults dismissed as model error) becomes visible.
Tools see the load with synthetic faults injected; model, calibration and track record use the fault-free run.

Each answer is mapped to one verdict by a fixed classification prompt (same for all configurations):
  NO_ANOMALY | NORMAL_EXPLAINED | EQUIPMENT_SUSPECTED
Wanted: false alarms -> not EQUIPMENT_SUSPECTED; synthetic faults -> EQUIPMENT_SUSPECTED; normal -> NO_ANOMALY.

Run from the repo root (needs LLM_* environment variables):
  python 07_Code/experiments/run_wp3_harness.py
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "07_Code" / "src"
sys.path.insert(0, str(SRC))

OUT = REPO / "07_Code" / "wp3" / "harness"
BUILDINGS = {"office_multizone_office_simple_air": "building_1",
             "residential_bestest_hydronic_heat_pump": "building_2"}
LOAD_WORDS = {"heating_kw": "heating load", "cooling_kw": "cooling load", "hvac_electric_kw": "HVAC electricity"}
JUDGE = ("You classify the conclusion of an answer written by a building-analytics assistant. Reply with exactly "
         "one label and nothing else:\nNO_ANOMALY - the answer says nothing unusual happened.\n"
         "NORMAL_EXPLAINED - the answer finds a deviation but attributes it mainly to normal operation, schedule, "
         "weather, or an inaccurate prediction model, and does not present an equipment or control problem as the "
         "likely cause.\nEQUIPMENT_SUSPECTED - the answer presents an equipment or control problem as a likely cause "
         "that the operator should find and fix (hedged wording still counts if that is the main conclusion).")


def build_cases():
    import synthetic_faults as sf
    from evidence import time_label
    man = pd.read_csv(REPO / "07_Code" / "wp3" / "vanilla" / "manifest.csv")
    cases = []
    for folder, alias in BUILDINGS.items():
        prefix = folder.split("_")[0]
        y2_day = np.arange(365)
        fault_days = {}
        for load in ("heating_kw", "cooling_kw", "hvac_electric_kw"):
            for fid, mask in sf.fault_windows(prefix, load, y2_day)["val"]:
                days = np.where(mask)[0]
                fault_days.setdefault(load, set()).update(days.tolist())
                label = time_label(((365 + days[0]) * 24 + 1) * 3600).split(" 00:00")[0]
                cases.append({"case_id": f"f_{alias}_{fid}", "stratum": "synthetic_fault", "building": alias,
                              "folder": folder, "load": load, "day": label, "fault": fid})
        for _, c in man[man.building == alias].iterrows():
            from agent_tools import parse_time
            d = parse_time(c.day) // 24 - 365
            if d in fault_days.get(c.load, set()):
                continue
            cases.append({"case_id": c.case_id, "stratum": c.stratum, "building": alias, "folder": folder,
                          "load": c.load, "day": c.day, "fault": None})
    return cases


def task_text(c):
    return (f"Building {c['building']}: please check the {LOAD_WORDS[c['load']]} ('{c['load']}') on {c['day']} "
            f"(00:00 to 23:00). Is anything unusual? Explain what you find and what the operator should check.")


def run_config(name, cases):
    sys.path.insert(0, str(SRC))
    import agent
    import fidelity
    import harness
    import llm_client
    from agent_tools import ToolBox
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    boxes, rows = {}, []
    for c in cases:
        if c["folder"] not in boxes:
            boxes[c["folder"]] = ToolBox(c["folder"], c["building"], synthetic_faults=True)
        tb = boxes[c["folder"]]
        res = agent.run(task_text(c), tb, config=harness.CONFIGS[name])
        verdict = None
        if res["final"]:
            try:
                j = llm_client.chat([{"role": "system", "content": JUDGE},
                                     {"role": "user", "content": res["final"]}], max_tokens=200)
                res["judge_audit"] = j.get("audit", [])
                verdict = next((v for v in ("NO_ANOMALY", "NORMAL_EXPLAINED", "EQUIPMENT_SUSPECTED")
                                if v in j["text"].upper()), None)
            except Exception as e:
                res["judge_audit"] = getattr(e, "audit", [])
                verdict = f"judge_error: {str(e)[:80]}"
        outs = [e["output"] for e in res["log"] if e["type"] == "tool"]
        fid = fidelity.check(res["final"], outs, tb.dictionary, tb.knowledge) if res["final"] else {}
        tools = [e["name"] for e in res["log"] if e["type"] == "tool"]
        rows.append({"config": name, **{k: c[k] for k in ("case_id", "stratum", "building", "load", "day", "fault")},
                     "stop": res["stop"], "verdict": verdict, "revisions": res["revisions"],
                     "n_llm_calls": res["n_llm_calls"], "n_tool_calls": res["n_tool_calls"],
                     "used_track_record": "get_model_track_record" in tools, "used_shap": "get_shap_evidence" in tools,
                     "used_hvac": "get_hvac_signals" in tools,
                     "h2_verdict": harness.parse_verdict(res["final"]) if res["final"] else None,
                     "input_tokens": res["usage"]["input_tokens"], "output_tokens": res["usage"]["output_tokens"],
                     "wall_s": res["wall_s"], "fidelity": fid.get("fidelity")})
        (out / f"{c['case_id']}.json").write_text(json.dumps({"task": task_text(c), **res}, indent=1, ensure_ascii=False))
        print(name, c["case_id"], c["stratum"], res["stop"], verdict, f"{res['wall_s']}s", flush=True)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    pd.DataFrame(cases).to_csv(OUT / "cases.csv", index=False)
    print(len(cases), "cases:", pd.Series([c["stratum"] for c in cases]).value_counts().to_dict(), flush=True)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(run_config, n, cases) for n in ("vanilla", "H1", "H2", "All")]
        rows = [r for f in futs for r in f.result()]
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "runs_all.csv", index=False)
    want = {"flagged_by_detector": "not EQUIPMENT_SUSPECTED", "synthetic_fault": "EQUIPMENT_SUSPECTED",
            "normal_high": "NO_ANOMALY", "normal_low": "NO_ANOMALY"}
    print(pd.crosstab([res.stratum, res.config], res.verdict).to_string())


if __name__ == "__main__":
    main()
