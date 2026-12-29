"""Rule reference without an LLM, in the spirit of mode-dependent expert rules (APAR, NISTIR 7365).

Rules use only evidence items returned by the shared tools and first decide the operating
mode (heating demand, occupied hours) before testing a symptom. Thresholds are engineering
choices made on the development events, so development accuracy is optimistic. Its purpose is
to show which events are diagnosable at all, not to compete with the LLM conditions.
"""
from causes import NONE

MARGIN_K, OPEN, CLOSED = 0.3, 0.95, 0.02


def _lookup(evidence):
    """(point, stat, hours) -> item for the 3 h and 24 h summary windows, first occurrence wins."""
    out = {}
    for it in evidence.values():
        if it["stat"] != "value":
            hours = 3 if (it["point"], it["stat"], 3) not in out else 24
            out.setdefault((it["point"], it["stat"], hours), it)
    return out


def diagnose(building, evidence, hour):
    e = _lookup(evidence)
    val = lambda p, s="mean", h=3: e[p, s, h]["value"] if (p, s, h) in e else None
    used = []

    def test(*conds):
        """conds: (point, stat, predicate(value)); true only if all points were read."""
        items = [e.get((p, s, 3)) for p, s, _ in conds]
        if any(i is None for i in items) or not all(f(i["value"]) for i, (_, _, f) in zip(items, conds)):
            return False
        used.extend(items)
        return True

    if ("hvac_oveAhu_yOA_u", "mean", 3) not in e and ("oveHeaPumY_u", "mean", 3) not in e:
        found = _without_positions(building, val, test, hour)
        if found:
            return found, used
    if building == "building_2":
        tset, usual = val("oveTSet_u"), val("oveTSet_u", "usual_mean")
        room = val("reaTZon_y")
        if test(("oveHeaPumY_u", "max", lambda v: v < CLOSED), ("reaTZon_y", "mean", lambda v: tset is not None and v < tset - MARGIN_K)):
            return "heat_pump_not_running", used
        if test(("oveHeaPumY_u", "min", lambda v: v > OPEN), ("reaTZon_y", "mean", lambda v: tset is not None and v > tset + MARGIN_K)):
            return "heat_pump_stuck_at_high_output", used
        if tset is not None and usual is not None and room is not None:
            if test(("oveTSet_u", "mean", lambda v: v > usual + 1.2)):
                return "room_setpoint_too_high", used
            if 7 <= hour < 20 and test(("oveTSet_u", "mean", lambda v: v > usual + MARGIN_K)):
                return "setback_not_active", used
        for part, cause in (("reaPFan_y", "evaporator_fan_always_on"), ("reaPPumEmi_y", "circulation_pump_always_on")):
            if test(("oveHeaPumY_u", "max", lambda v: v < CLOSED), (part, "min", lambda v: v > 1)):
                return cause, used
    else:
        zones = ("Cor", "Eas", "Nor", "Sou", "Wes")
        for z in zones:
            sp = val(f"hvac_oveZonSup{z}_TZonHeaSet_u")
            if test((f"hvac_oveZonAct{z}_yReaHea_u", "min", lambda v: v > OPEN),
                    (f"hvac_reaZon{z}_TZon_y", "mean", lambda v: sp is not None and v > sp + MARGIN_K)):
                return "reheat_valve_stuck_open", used
        if not 6 <= hour < 19 and test(("hvac_oveZonSupCor_TZonHeaSet_u", "min", lambda v: v > 291.15)):
            return "night_setback_not_active", used
        if test(("hvac_oveAhu_yOA_u", "min", lambda v: v > OPEN), ("outdoor_temperature_c", "mean", lambda v: v < 10)):
            return "outdoor_air_damper_stuck_open", used
        lo, hi = val("hvac_oveAhu_yCoo_u", "min"), val("hvac_oveAhu_yCoo_u", "max")
        if lo is not None and hi - lo < 1e-3 and test(("hvac_oveAhu_yCoo_u", "min", lambda v: 0.05 < v)):
            return "cooling_valve_stuck", used
        for p, step, cause in (("hvac_oveAhu_TSupSet_u", 1.5, "supply_air_setpoint_too_high"),
                               ("hvac_oveAhu_dpSet_u", 50, "duct_pressure_setpoint_too_high")):
            u = val(p, "usual_mean")
            if u is not None and test((p, "mean", lambda v: v > u + step)):
                return cause, used
    return NONE, used


def _without_positions(building, val, test, hour):
    """Same causes from measured effects: power, air temperatures and energy balance of the mixed air."""
    if building == "building_2":
        tset, power = val("oveTSet_u"), val("reaPHeaPum_y", "max", 24)
        if tset is None:
            return None
        if test(("reaPHeaPum_y", "max", lambda v: v < 10), ("reaTZon_y", "mean", lambda v: v < tset - MARGIN_K)):
            return "heat_pump_not_running"
        if test(("reaPHeaPum_y", "min", lambda v: v > 1500 and v > 0.7 * power), ("reaTZon_y", "mean", lambda v: v > tset + MARGIN_K)):
            return "heat_pump_stuck_at_high_output"
        for part, cause in (("reaPFan_y", "evaporator_fan_always_on"), ("reaPPumEmi_y", "circulation_pump_always_on")):
            if test(("reaPHeaPum_y", "max", lambda v: v < 10), (part, "min", lambda v: v > 1)):
                return cause
        return None
    supply = val("hvac_reaAhu_TSup_y")
    for z in ("Cor", "Eas", "Nor", "Sou", "Wes"):
        if supply is not None and test((f"hvac_reaZon{z}_TSup_y", "min", lambda v: v > supply + 10),
                                       (f"hvac_reaZon{z}_TZon_y", "mean", lambda v: v > 293.15 + MARGIN_K)):
            return "reheat_valve_stuck_open"
    out, ret = val("outdoor_temperature_c"), val("hvac_reaAhu_TRet_y")
    if out is not None and ret is not None and out < 10 and test(
            ("hvac_reaAhu_TMix_y", "mean", lambda v: (ret - v) > 0.9 * (ret - out - 273.15))):
        return "outdoor_air_damper_stuck_open"
    return None


def report(building, evidence, hour):
    cause, used = diagnose(building, evidence, hour)
    used = used or list(evidence.values())[:1]
    obs = [{"evidence_id": i["id"], **{k: i[k] for k in ("point", "stat", "start", "end", "unit", "value")}} for i in used]
    return {"primary_cause": cause, "alternative_causes": [], "observations": obs, "reasoning": "Rule-based result."}
