"""Deterministic check of one attribution report (WP3 main metric, WP2 numeric correctness).

A report passes if its schema is valid, it cites at least one number, and EVERY cited number
was returned in this run and can be recomputed from the frozen event data with the same point,
statistic, window, unit and value. Passing says nothing about whether the cause is right.
"""
import json
import re

from causes import CAUSES

FIELDS = ("point", "stat", "start", "end", "unit")
NUMBER = re.compile(r"(?<![\w.:])-?\d+\.\d+")


def parse_json(text):
    """Accept a bare JSON object or one fenced block; anything else is a format error."""
    m = re.fullmatch(r"\s*(?:```(?:json)?\s*)?(\{.*\})\s*(?:```)?\s*", text or "", re.S)
    if not m:
        raise ValueError("answer is not a single JSON object")
    return json.loads(m.group(1))


def schema_errors(report, building):
    if not isinstance(report, dict):
        return ["report is not an object"]
    err, allowed = [], CAUSES[building]
    if report.get("primary_cause") not in allowed:
        err.append("primary_cause not in the list")
    alt = report.get("alternative_causes")
    if not isinstance(alt, list) or any(a not in allowed for a in alt):
        err.append("alternative_causes not in the list")
    if not isinstance(report.get("reasoning"), str) or not report["reasoning"].strip():
        err.append("reasoning missing")
    obs = report.get("observations")
    if not isinstance(obs, list) or not all(isinstance(o, dict) for o in obs):
        err.append("observations must be a list of objects")
    return err


def check(report, event, evidence):
    """evidence: id -> item returned to the model in this run."""
    err = schema_errors(report, event.info["building"])
    rows = []
    for o in (report.get("observations") if not err else []) or []:
        item, bad = evidence.get(o.get("evidence_id")), []
        if item is None:
            bad.append("unknown_id")
        else:
            bad += [f for f in FIELDS if o.get(f) != item[f]]
            truth, v = event.compute(*(item[f] for f in ("point", "stat", "start", "end"))), o.get("value")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or truth is None or abs(v - truth) > 5e-4:
                bad.append("value")
        rows.append(bad)
    cited = [abs(float(o["value"])) for o, b in zip(report.get("observations", []), rows) if not b] if rows else []
    text = [abs(float(x)) for x in NUMBER.findall(report.get("reasoning", ""))] if not err else []
    loose = [x for x in text if not any(abs(x - c) <= 0.0501 for c in cited)]
    return {"schema_errors": err, "n_observations": len(rows), "n_correct": sum(not b for b in rows),
            "errors": rows, "verified": not err and bool(rows) and not any(rows),
            "uncited_numbers_in_text": len(loose)}
