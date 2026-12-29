"""T0/T1 and WP2 workflows on a small made-up event; no network and no chair data."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import attribution as at  # noqa: E402
import attribution_score as score  # noqa: E402
from causes import CAUSES, LABEL_OF  # noqa: E402
from context_builder import check_leaks  # noqa: E402
from report_check import check  # noqa: E402
from telemetry import Event, Tools  # noqa: E402

SHAP = [{"driver": f"d{i}", "contribution_kw": 3.0 - i, "direction": "raises", "typical_size_kw": 1.0} for i in range(4)]


@pytest.fixture
def event(tmp_path):
    n = 192
    t = 3600 * (365 * 24 + np.arange(1, n + 1))
    cols = {p: np.arange(n, dtype=float) for s in at.fixed_plan("building_2", "heating_kw") if s != at.KNOWLEDGE for p in s}
    pd.DataFrame({"sim_time_s": t, **cols}).to_csv(tmp_path / "telemetry.csv", index=False)
    info = dict(building="building_2", trigger_load="heating_kw", alarm_confirmed="Jan 08 23:00, Tue", cutoff_s=int(t[-1]),
                hour=23, detector=dict(scheme="D", k=1.0, d=3, g=6))
    (tmp_path / "event.json").write_text(json.dumps(info))
    (tmp_path / "shap.json").write_text(json.dumps(SHAP))
    return Event(tmp_path)


def good_report(evidence, **extra):
    i = next(iter(evidence.values()))
    return {"primary_cause": "heat_pump_not_running", "alternative_causes": [], "reasoning": "x", "observations": [
        {"evidence_id": i["id"], **{k: i[k] for k in ("point", "stat", "start", "end", "unit", "value")}}], **extra}


class FakeLLM:
    """Plays scripted planning steps, then cites the first evidence item it finds in the prompt."""
    def __init__(self, plans=(), report=None, usage=(1000, 100)):
        self.plans, self.report, self.usage, self.prompts = list(plans), report, usage, []

    def __call__(self, messages, max_tokens):
        text = messages[1]["content"]
        self.prompts.append(text)
        if "Choose the next step" in text:
            out = self.plans.pop(0) if self.plans else {"action": "stop"}
        else:
            v = next(l for l in text.splitlines() if l.startswith("E001|")).split("|")
            item = dict(zip(("id", "point", "stat", "start", "end", "unit"), v), value=float(v[-1]))
            out = self.report or good_report({"x": item}, main_drivers=[{"driver": f"d{i}", "direction": "raises"} for i in range(3)])
        return {"text": out if isinstance(out, str) else json.dumps(out), "usage": dict(zip(("input_tokens", "output_tokens"), self.usage)), "model": "fake"}


def test_event_rejects_data_after_the_alarm(event, tmp_path):
    d = pd.read_csv(tmp_path / "telemetry.csv")
    d.loc[len(d)] = d.iloc[-1] + 3600
    d.loc[len(d) - 1, "sim_time_s"] = d.sim_time_s.iloc[-2] + 3600
    d.to_csv(tmp_path / "telemetry.csv", index=False)
    with pytest.raises(ValueError, match="alarm confirmation"):
        Event(tmp_path)


def test_statistics_and_usual_mean(event):
    ev = {(i["stat"], i["start"]): i["value"] for i in Tools(event, 3).read_points(["reaTZon_y"])}
    last3 = event.label(189)
    assert (ev["mean", last3], ev["min", last3], ev["max", last3]) == (190, 189, 191)
    assert ev["usual_mean", last3] == 190 - 24 * 4                       # mean over 1..7 days back


@pytest.mark.parametrize("change", [{"value": 1.234}, {"stat": "max"}, {"start": "Jan 01 00:00, Tue"}, {"unit": "kWh"},
                                    {"point": "reaTSup_y"}, {"evidence_id": "E999"}, {"value": True}])
def test_one_wrong_field_fails_the_whole_report(event, change):
    tools = Tools(event, 3)
    tools.read_points(["reaTZon_y"])
    r = good_report(tools.evidence)
    assert check(r, event, tools.evidence)["verified"]
    r["observations"].append({**copy.deepcopy(r["observations"][0]), **change})
    assert not check(r, event, tools.evidence)["verified"]


def test_report_without_numbers_is_not_verified(event):
    assert not check({**good_report({"a": dict.fromkeys(("id", "point", "stat", "start", "end", "unit", "value"))}), "observations": []},
                     event, {})["verified"]


def test_t0_and_t1_get_the_same_start_and_report_prompt(event):
    a, b = FakeLLM(), FakeLLM([{"action": "read_points", "points": ["reaTZon_y"]}])
    r0, r1 = at.run_t0(event, a), at.run_t1(event, b)
    assert a.prompts[-1].split("## Evidence")[0] == b.prompts[0].split("## Evidence")[0]
    assert a.prompts[-1].split("## Task")[1] == b.prompts[-1].split("## Task")[1]
    assert (r0["tool_calls"], r1["tool_calls"]) == (6, 1) and r0["failure"] is None and r1["failure"] is None
    assert r1["reported_tokens"]["input"] == 3000                                  # two planning calls and one report


def test_t1_respects_call_and_token_limits_and_still_reports(event):
    more = [{"action": "read_points", "points": ["reaTZon_y"]}] * 20
    r = at.run_t1(event, FakeLLM(more))
    assert r["tool_calls"] == at.LIMITS["max_tool_calls"] and r["report"]
    r = at.run_t1(event, FakeLLM(more), {**at.LIMITS, "max_total_tokens": 9000})
    assert r["report"] and sum(r["tokens"].values()) <= 9000 and r["tool_calls"] < 6


def test_failures_are_logged_not_raised(event):
    r = at.run_t0(event, FakeLLM(report="no json"))
    assert r["failure"] == "format" and r["report"] is None and sum(e["type"] == "llm" for e in r["log"]) == 2

    def broken(*_):
        raise RuntimeError("HTTP 500")
    assert at.run_t1(event, broken)["failure"] == "provider_error"


def test_wp2_conditions_differ_only_by_the_building_description(event):
    a, b = FakeLLM(), FakeLLM()
    ra, rb = at.CONDITIONS["shap_only"](event, a), at.CONDITIONS["shap_knowledge"](event, b)
    extra = [l for l in b.prompts[0].splitlines() if l not in a.prompts[0].splitlines()]
    assert len(extra) == 1 and extra[0].startswith("Building description")
    assert score.drivers(ra["report"], SHAP) == score.drivers(rb["report"], SHAP) == 1
    assert score.drivers({"main_drivers": [{"driver": "d0", "direction": "lowers"}, {"driver": "d1", "direction": "raises"}, {"driver": "d3", "direction": "raises"}]}, SHAP) == pytest.approx(1 / 3)


def test_cause_lists_are_neutral_and_complete():
    check_leaks(CAUSES)
    assert all(LABEL_OF[k] in CAUSES["building_1" if k[0] == "O" else "building_2"] for k in LABEL_OF if k != "clean")


def test_paired_bootstrap_averages_repeats_first():
    t = pd.DataFrame([dict(building="b", block=b, event=b, condition=c, repeat=r, correct=(c == "T1") and r < k)
                      for b, k in (("x", 1), ("y", 2)) for c in ("T0", "T1") for r in range(2)])
    p = score.paired(t, "T0", "T1", "correct", n=200)
    assert p["difference"] == 0.75 and (p["events"], p["blocks"]) == (2, 2) and p["ci_low"] >= 0.5 and p["ci_high"] <= 1


def test_no_positions_view_hides_actuators_but_not_setpoints(event, tmp_path):
    hidden = Event(tmp_path, "no_positions")
    assert set(event.points) - set(hidden.points) == {"oveHeaPumY_u", "ovePum_u", "oveFan_u"} and "oveTSet_u" in hidden.points
    r = at.run_t0(hidden, FakeLLM())
    assert r["failure"] is None and all(e.get("ok", True) for e in r["log"]) and "oveHeaPumY_u" not in r["points"]


def test_right_label_needs_the_key_symptoms(event):
    tools = Tools(event, 3)
    tools.read_points(["reaTZon_y", "reaPHeaPum_y", "reaCOP_y"])
    by_point = {i["point"]: good_report({"x": i})["observations"][0] for i in tools.evidence.values()}
    r = good_report(tools.evidence)
    for points, expected in ((["reaTZon_y", "reaPHeaPum_y"], True), (["reaTZon_y"], False), (["reaCOP_y"], False)):
        r["observations"] = [by_point[p] for p in points]
        assert score.key_evidence(r, check(r, event, tools.evidence), "heat_pump_not_running") is expected
    assert score.key_evidence(r, check(r, event, tools.evidence), "setback_not_active") is False
    assert np.isnan(score.key_evidence(r, {}, "no_equipment_problem"))
    assert set(score.KEY_EVIDENCE) == {v for k, v in LABEL_OF.items() if k != "clean"}


def test_classifier_hides_the_same_points():
    import fault_classifier
    import telemetry
    assert fault_classifier.POSITIONS.pattern == telemetry.POSITIONS.pattern
