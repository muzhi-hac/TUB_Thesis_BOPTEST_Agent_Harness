import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mechanism as mc  # noqa: E402
from causes import CAUSES  # noqa: E402

B = "building_2"
CHANGE = {v: 0 for v in mc.VARIABLES[B]} | dict(room_setpoint=1, compressor_output=1, heating_load=1, floor_heat=1, room_temperature=1, heat_pump_power=1)


def link(u, a, v, b):
    return {"from": u, "from_change": a, "to": v, "to_change": b}


GOOD = [link("room_setpoint", "up", "compressor_output", "up"), link("compressor_output", "up", "heating_load", "up"),
        link("heating_load", "up", "floor_heat", "up"), link("floor_heat", "up", "room_temperature", "up")]
REF = mc.reference(B, "room_setpoint_too_high", "heating_kw", CHANGE)


def rep(m):
    return {"primary_cause": "room_setpoint_too_high", "mechanism": m}


def test_graph_uses_known_variables_and_every_cause_has_an_entry():
    for b, g in mc.GRAPH.items():
        assert {v for e in g for v in e} <= set(mc.VARIABLES[b])
        for c in CAUSES[b]:
            o = mc.origin(c, b)
            assert o is None or o in mc.VARIABLES[b], (b, c)


def test_correct_chain_scores_one():
    assert mc.mechanism_f1(rep(GOOD), REF)["mech_f1"] == 1
    assert mc.physical_score(rep(GOOD), B, CHANGE, CHANGE) == 1


def test_wrong_sign_reversed_and_invented_links_lose_points():
    wrong = [link("room_setpoint", "up", "compressor_output", "down")]
    back = [link(x["to"], x["to_change"], x["from"], x["from_change"]) for x in GOOD]
    assert mc.mechanism_f1(rep(wrong), REF)["mech_f1"] == 0
    assert mc.mechanism_f1(rep(back), REF)["mech_f1"] == 0
    extra = mc.mechanism_f1(rep(GOOD + [link("solar_radiation", "up", "room_temperature", "up")]), REF)
    assert extra["mech_precision"] == pytest.approx(.8) and extra["mech_recall"] == 1
    assert mc.physical_score(rep(wrong), B, CHANGE, CHANGE) < 1
    assert mc.mechanism_f1(rep([]), REF)["mech_f1"] == 0


def test_evidence_f1_punishes_missing_irrelevant_and_wrong_values():
    event = SimpleNamespace(info={"building": B}, points=dict.fromkeys(["oveTSet_u", "oveHeaPumY_u", "heating_kw", "reaQFloHea_y", "reaTZon_y", "reaCOP_y"]))
    obs = lambda *p: {"observations": [{"point": x} for x in p]}
    full = obs("oveTSet_u", "oveHeaPumY_u", "heating_kw", "reaQFloHea_y", "reaTZon_y")
    assert mc.evidence_f1(full, [[]] * 5, REF, event)["ev_f1"] == 1
    part = mc.evidence_f1(obs("oveTSet_u", "reaCOP_y"), [[], []], REF, event)
    assert part["ev_precision"] == .5 and part["ev_recall"] == pytest.approx(.2)
    assert mc.evidence_f1(obs("oveTSet_u"), [["value"]], REF, event)["ev_f1"] == 0


def test_link_format():
    assert mc.links_error(rep(GOOD), B) is None
    assert mc.links_error(rep([]), B)
    assert mc.links_error(rep([link("room_setpoint", "up", "nothing", "up")]), B)
    assert mc.links_error(rep(GOOD * 2), B)


def test_control_knowledge_is_nested_and_has_sources_and_no_hints():
    import json

    import wp2
    from context_builder import check_leaks
    ctx = Path(__file__).resolve().parents[1] / "contexts"
    for b in mc.VARIABLES:
        k = json.loads((ctx / b / "control_knowledge.json").read_text())
        assert all(e["id"] and e["section"] and e["text"] for e in k["entries"]) and all(o["reason"] for o in k["omitted"])
        assert len({e["id"] for e in k["entries"]}) == len(k["entries"])
        text = wp2.control_text(b)
        check_leaks(text, extra_forbidden=["multizone_office", "bestest", "boptest"])
        assert sum(map(len, text.values())) == len(k["entries"])


def test_control_condition_does_not_change_the_shared_event(monkeypatch):
    import wp2
    seen = {}
    monkeypatch.setattr(wp2, "run_wp2", lambda e, llm, limits, knowledge: seen.update(k=e.knowledge))
    event = SimpleNamespace(info={"building": B}, knowledge={"building": 1})
    wp2.run_control(event, None)
    assert set(seen["k"]) == {"building", "control_documentation"} and event.knowledge == {"building": 1}


def test_adding_a_condition_kept_the_prompts_of_the_first_two():
    import wp2
    assert wp2.prompt_hash("wp2_shap") == wp2.prompt_hash("wp2_knowledge") == wp2.prompt_hash() != wp2.prompt_hash("wp2_control")
