"""Manifest of everything that must not change once the held-out test starts.

write: store hashes and settings. check: compare the current state with the manifest, exit 1 on any difference.
The manifest is a DRAFT until the fault list and dates are agreed; write it again only before the first test run.
Usage: python 07_Code/experiments/freeze.py write|check [--file 07_Code/wp1/freeze.json]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src"), str(REPO / "07_Code" / "experiments")]
FILES = ["07_Code/src/" + f + ".py" for f in ("splits", "features", "models", "calibration", "detection", "metrics", "telemetry", "report_check",
                                              "causes", "expert_rules", "attribution", "mechanism", "wp2", "context_builder", "evidence", "llm_client")] + \
        ["07_Code/experiments/" + f + ".py" for f in ("history_screen", "wp1_compare", "wp1_select", "fault_classifier", "residual_classifier", "wp3_events", "attribution_run",
                                                      "attribution_score", "wp2_reference", "wp2_score", "test_plan")] + \
        ["07_Code/boptest/dev_pairs.py", "07_Code/boptest/dev_pairs_ext.py", "07_Code/wp1/test_plan.csv"] + \
        [f"07_Code/contexts/building_{b}/{n}.json" for b in (1, 2) for n in ("building_knowledge", "data_dictionary")]


def state():
    import attribution
    import history_screen as hs
    import wp2
    return {
        "status": "draft, not yet agreed",
        "wp1": {"history": "D: t-24..t-1 for all families", "detector": {"building_1": "lightgbm", "building_2": "lightgbm"}, "hyperparameters": "class defaults", "seed": 0,
                "d": hs.D, "g": hs.G, "min_width_kw": hs.W_MIN, "min_day_specificity": hs.MIN_SPEC},
        "llm": {"model": "gpt-6.1-sol", "conditions": ["T0", "T1", *wp2.CONDITIONS], "repeats": 3, "point_views": ["full", "no_positions"], "limits": attribution.LIMITS},
        "metrics": ["verification pass rate (WP3 primary)", "evidence F1, mechanism F1, physical consistency (WP2)", "top-1 accuracy", "correct with key evidence", "coverage", "failure rate", "stability", "tokens", "time"],
        "sha256": {f: hashlib.sha256((REPO / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in FILES}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["write", "check"])
    ap.add_argument("--file", type=Path, default=REPO / "07_Code/wp1/freeze.json")
    a = ap.parse_args()
    now = json.loads(json.dumps(state()))
    if a.action == "write":
        a.file.write_text(json.dumps(now, indent=1) + "\n")
        print("wrote", a.file.name, len(now["sha256"]), "files")
    else:
        old = json.loads(a.file.read_text())
        diff = [k for k in now if k != "sha256" and now[k] != old.get(k)] + [f for f in now["sha256"] if now["sha256"][f] != old["sha256"].get(f)]
        print("unchanged" if not diff else "CHANGED: " + ", ".join(diff))
        sys.exit(bool(diff))
