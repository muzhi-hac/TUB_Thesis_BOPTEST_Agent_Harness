"""WP2 conditions scored with Evidence F1, Mechanism F1 and Physical Consistency Score.

wp2_control additionally receives the complete control sections of the official test-case documentation (see
experiments/control_knowledge.py). It was added after the first two conditions had been scored.
Same measurements, SHAP table, variable list, limits and report format in both conditions; only
wp2_knowledge also receives the building description. The report additionally holds a mechanism.
"""
import copy
import hashlib
import inspect
import json
from pathlib import Path

import attribution as at
import mechanism as mc


@at._guard
def run_wp2(run, knowledge):
    building = run.event.info["building"]
    for step in at.fixed_plan(building, run.event.info["trigger_load"], run.event.point_view):
        if step != at.KNOWLEDGE or knowledge:
            run.query(step)
    run.parts.append("SHAP of the p50 prediction, mean of the alarm hours: " + at.json.dumps(run.event.shap))
    names = [s["driver"] for s in run.event.shap]

    def wanted(r):
        d = r.get("main_drivers")
        if not (isinstance(d, list) and len(d) == 3 and all(isinstance(x, dict) and x.get("driver") in names and x.get("direction") in ("raises", "lowers") for x in d)
                and len({x["driver"] for x in d}) == 3):
            return "main_drivers must hold three different SHAP drivers"
        return mc.links_error(r, building)
    return run.report(at.DRIVERS + mc.instruction(building), wanted)


def control_text(building):
    """Section -> sentences, without ids and sources (those are for the reviewer, not for the model)."""
    k = json.loads((Path(__file__).resolve().parents[1] / "contexts" / building / "control_knowledge.json").read_text())
    out = {}
    for e in k["entries"]:
        out.setdefault(e["section"], []).append(e["text"])
    return out


def run_control(event, llm, limits=at.LIMITS):
    full = copy.copy(event)            # the event object is shared by the other conditions
    full.knowledge = {**event.knowledge, "control_documentation": control_text(event.info["building"])}
    return run_wp2(full, llm, limits, knowledge=True)


CONDITIONS = {"wp2_shap": lambda e, llm, limits=at.LIMITS: run_wp2(e, llm, limits, knowledge=False),
              "wp2_knowledge": lambda e, llm, limits=at.LIMITS: run_wp2(e, llm, limits, knowledge=True),
              "wp2_control": run_control}


def prompt_hash(condition=None):
    text = inspect.getsource(run_wp2) + "".join(mc.instruction(b) for b in mc.VARIABLES)
    if condition == "wp2_control":
        text += inspect.getsource(run_control) + json.dumps([control_text(b) for b in mc.VARIABLES])
    return hashlib.sha256(text.encode()).hexdigest()[:16]
