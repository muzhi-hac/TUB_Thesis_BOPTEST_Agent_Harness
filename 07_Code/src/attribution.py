"""WP3 workflows T0 (fixed queries) and T1 (agent-chosen queries), and the two WP2 conditions.

T0 and T1 share the model, initial information, tools, report prompt and limits. They differ
only in who picks the next query. T1 planning is paid from the same token and time budget.
The token budget uses one local estimate (characters / 4) because the usage reported by the
provider varied for equal prompts; reported usage is logged as well.
WP2 uses the T0 measurements plus SHAP; condition "knowledge" adds the building description.
Every run starts from an empty state. `llm(messages, max_tokens) -> {"text", "usage", "model"}`.
"""
import json
import time

from causes import CAUSES
from context_builder import check_leaks
from report_check import parse_json, schema_errors
from telemetry import Tools

LIMITS = {"max_tool_calls": 6, "max_total_tokens": 80_000, "max_wall_s": 300,
          "report_tokens": 2500, "plan_tokens": 600}
_ZONES = ("Cor", "Eas", "Nor", "Sou", "Wes")
KNOWLEDGE = "building_knowledge"

SYSTEM = ("You help a building operator find out why a load alarm was raised. Measurements end at the alarm. "
          "An alarm can also come from normal operation or from the prediction model being wrong. "
          "Use only the evidence you are given and answer with JSON only.")
REPORT = (
    'Write the attribution report as one JSON object:\n'
    '{"primary_cause": "<one name from the cause list>", "alternative_causes": ["<names from the list>"], '
    '"observations": [{"evidence_id": "E001", "point": "...", "stat": "...", "start": "...", "end": "...", '
    '"unit": "...", "value": 0.0}], "reasoning": "<short text for the operator>"}\n'
    'Cite 2 to 6 observations that support the primary cause and copy every field exactly from the evidence. '
    'Use insufficient_evidence if no single cause is supported.')
DRIVERS = ('\nAlso add "main_drivers": the three most important drivers of the prediction from the SHAP table, as '
           '[{"driver": "...", "direction": "raises" or "lowers"}], most important first. SHAP explains the '
           'prediction, not the physical cause.')
PLAN = ('Choose the next step. Answer with one JSON object, either\n'
        '{"action": "read_points", "points": ["<1 to 6 point names>"], "view": "summary" or "hourly"},\n'
        '{"action": "read_knowledge"} or {"action": "stop"}.\n'
        'summary = mean, min, max of the last 3 h and 24 h and the usual mean of the same clock hours on the previous '
        '7 days; hourly = the last 12 values. Stop when the evidence is sufficient. Queries left: ')


def fixed_plan(building, load, point_view="full"):
    """T0 order: load vs. prediction, weather, rooms, equipment (two steps), building description."""
    first = [load, f"{load}.p10", f"{load}.p50", f"{load}.p90"]
    weather = ["outdoor_temperature_c", "global_horizontal_solar_w_m2"]
    if point_view == "no_positions" and building == "building_1":
        return [first, weather + ["hvac_reaAhu_PFanSup_y", "heaPum_reaPHeaPum_y", "chi_reaPChi_y"],
                [f"hvac_reaZon{z}_TZon_y" for z in _ZONES] + ["hvac_oveZonSupCor_TZonHeaSet_u"],
                ["hvac_reaAhu_TMix_y", "hvac_reaAhu_TRet_y", "hvac_oveAhu_TSupSet_u", "hvac_reaAhu_TSup_y",
                 "hvac_oveAhu_dpSet_u", "hvac_reaAhu_dp_sup_y"],
                [f"hvac_reaZon{z}_TSup_y" for z in _ZONES], KNOWLEDGE]
    if building == "building_1":
        return [first, weather + ["hvac_reaAhu_PFanSup_y", "heaPum_reaPHeaPum_y", "chi_reaPChi_y"],
                [f"hvac_reaZon{z}_TZon_y" for z in _ZONES] + ["hvac_oveZonSupCor_TZonHeaSet_u"],
                ["hvac_oveAhu_yOA_u", "hvac_oveAhu_TSupSet_u", "hvac_reaAhu_TSup_y", "hvac_oveAhu_dpSet_u",
                 "hvac_oveAhu_yCoo_u", "hvac_oveAhu_yFan_u"],
                [f"hvac_oveZonAct{z}_yReaHea_u" for z in _ZONES], KNOWLEDGE]
    return [first, weather + ["Occupancy[1]"], ["reaTZon_y", "oveTSet_u"],
            ["reaPHeaPum_y", "reaPFan_y", "reaPPumEmi_y"] + (["oveHeaPumY_u", "oveFan_u", "ovePum_u"] if point_view == "full" else []),
            ["reaTSup_y", "reaTRet_y", "reaQFloHea_y", "reaCOP_y"], KNOWLEDGE]


class Run:
    def __init__(self, event, llm, limits):
        self.event, self.llm, self.lim = event, llm, limits
        self.tools = Tools(event, limits["max_tool_calls"])
        self.parts, self.log = [], []
        self.tokens, self.t0 = {"input": 0, "output": 0}, time.perf_counter()
        self.reported = {"input": 0, "output": 0}
        i = event.info
        self.intro = "\n\n".join([
            f"## Alarm\nBuilding: {i['building']}. Load: {i['trigger_load']}. Confirmed at the end of the hour starting {i['alarm_confirmed']}. "
            f"Rule: |observed - p50| / max(p90 - p10, 0.5 kW) > {i['detector']['k']} for {i['detector']['d']} hours.",
            "## Cause list\n" + "\n".join(f"- {k}: {v}" for k, v in CAUSES[i["building"]].items()),
            "## Points\n" + "\n".join(f"{p} [{m['unit']}] {m['description']}" for p, m in event.points.items())])

    @property
    def used(self):
        return sum(self.tokens.values())

    def time_left(self):
        return self.lim["max_wall_s"] - (time.perf_counter() - self.t0)

    def ask(self, instruction, max_tokens, kind):
        user = "\n\n".join([self.intro, "## Evidence (evidence_id|point|stat|start|end|unit|value)\n" + ("\n".join(self.parts) or "none yet"), "## Task\n" + instruction])
        check_leaks({"text": SYSTEM + user})
        t = time.perf_counter()
        out = self.llm([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], max_tokens)
        u = out.get("usage") or {}
        a, b = (u.get("input_tokens", u.get("prompt_tokens")), u.get("output_tokens", u.get("completion_tokens")))
        for key, n in (("input", a), ("output", b)):
            self.reported[key] = None if n is None or self.reported[key] is None else self.reported[key] + n
        est = (len(SYSTEM + user) // 4, len(out["text"]) // 4)
        self.tokens["input"] += est[0]
        self.tokens["output"] += est[1]
        self.last_input = est[0]
        self.log.append({"type": "llm", "kind": kind, "text": out["text"], "model": out.get("model"), "input_tokens": est[0],
                         "output_tokens": est[1], "reported_usage": [a, b], "audit": out.get("audit", []), "latency_s": round(time.perf_counter() - t, 2)})
        return out["text"]

    def query(self, step, view="summary"):
        entry = {"type": "tool", "request": step, "view": view}
        try:
            if step == KNOWLEDGE:
                text = "Building description: " + json.dumps(self.tools.read_knowledge())
            else:
                items = self.tools.read_points(step, view)
                entry["evidence"] = [i["id"] for i in items]
                text = "\n".join("|".join(str(v) for v in i.values()) for i in items) or "no data for these points"
            entry["ok"] = True
        except (ValueError, RuntimeError, TypeError) as e:
            entry.update(ok=False, error=str(e)[:200])
            text = "Query failed: " + entry["error"]
        self.log.append(entry)
        self.parts.append(text)

    def report(self, extra="", wanted=lambda r: None):
        """One report call plus at most one format retry, within the same limits."""
        instruction, report, why = REPORT + extra, None, None
        for attempt in range(2):
            need = self.lim["report_tokens"] + (self.last_input if attempt else 0)
            if self.time_left() <= 0 or self.used + need > self.lim["max_total_tokens"]:
                why = why or "budget"
                break
            text = self.ask(instruction, self.lim["report_tokens"], "report")
            try:
                candidate = parse_json(text)
                errors = schema_errors(candidate, self.event.info["building"])
                errors += [e for e in [wanted(candidate)] if e] if not errors else []
                if not errors:
                    report, why = candidate, None
                    break
            except ValueError as e:
                errors = [str(e)[:120]]
            why = "format"
            instruction = REPORT + extra + "\nYour previous answer was rejected: " + "; ".join(errors)
        return self.finish(report, why)

    def finish(self, report, failure):
        over = self.used > self.lim["max_total_tokens"] or self.time_left() < 0
        return {"report": None if over else report, "failure": "budget" if over else failure, "log": self.log,
                "evidence": self.tools.evidence, "tool_calls": self.tools.calls,
                "points": sorted(self.tools.points_read), "tokens": self.tokens, "reported_tokens": self.reported,
                "wall_s": round(time.perf_counter() - self.t0, 2)}


def _guard(fn):
    """A provider error ends the run as a logged failure; it never disappears from the denominator."""
    def wrapped(event, llm, limits=LIMITS, **kw):
        run = Run(event, llm, limits)
        try:
            return fn(run, **kw)
        except (RuntimeError, OSError, KeyError) as e:
            run.log.append({"type": "llm_error", "audit": getattr(e, "audit", []), "error": type(e).__name__ + ": " + str(e)[:200]})
            return run.finish(None, "provider_error")
    return wrapped


@_guard
def run_t0(run):
    for step in fixed_plan(run.event.info["building"], run.event.info["trigger_load"], run.event.point_view):
        run.query(step)
    return run.report()


@_guard
def run_t1(run):
    lim, bad = run.lim, 0
    while run.tools.calls < lim["max_tool_calls"] and bad < 2:
        # Keep room for the final report, whose prompt is about as long as the next planning prompt.
        guess = getattr(run, "last_input", len(run.intro) // 4) + 1500
        if run.used + 2 * guess + lim["plan_tokens"] + lim["report_tokens"] > lim["max_total_tokens"] or run.time_left() < 60:
            run.log.append({"type": "stop", "reason": "budget reserve"})
            break
        text = run.ask(PLAN + str(lim["max_tool_calls"] - run.tools.calls), lim["plan_tokens"], "plan")
        try:
            step = parse_json(text)
            action = step.get("action")
            if action not in ("read_points", "read_knowledge", "stop"):
                raise ValueError("unknown action")
        except ValueError as e:
            bad += 1
            run.log.append({"type": "plan_error", "error": str(e)[:120]})
            run.parts.append("Planning answer rejected: " + str(e)[:120])
            continue
        if action == "stop":
            break
        run.query(KNOWLEDGE if action == "read_knowledge" else step.get("points"), step.get("view", "summary"))
    return run.report()


@_guard
def run_wp2(run, knowledge):
    for step in fixed_plan(run.event.info["building"], run.event.info["trigger_load"], run.event.point_view):
        if step != KNOWLEDGE or knowledge:
            run.query(step)
    names = [s["driver"] for s in run.event.shap]
    run.parts.append("SHAP of the p50 prediction, mean of the alarm hours: " + json.dumps(run.event.shap))

    def wanted(r):
        d = r.get("main_drivers")
        ok = isinstance(d, list) and len(d) == 3 and all(
            isinstance(x, dict) and x.get("driver") in names and x.get("direction") in ("raises", "lowers") for x in d)
        return None if ok and len({x["driver"] for x in d}) == 3 else "main_drivers must hold three different SHAP drivers"
    return run.report(DRIVERS, wanted)


CONDITIONS = {"T0": run_t0, "T1": run_t1,
              "shap_only": lambda e, llm, limits=LIMITS: run_wp2(e, llm, limits, knowledge=False),
              "shap_knowledge": lambda e, llm, limits=LIMITS: run_wp2(e, llm, limits, knowledge=True)}
