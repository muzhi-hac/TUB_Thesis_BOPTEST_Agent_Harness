"""WP2 metrics: Evidence F1, Mechanism F1 and Physical Consistency Score. No model, no human rating.

A mechanism is a list of links (from, from_change, to, to_change) over a closed list of variables. GRAPH holds the
direct physical effects of each system and their sign; it is used for scoring and never shown to a model.
Reference for a fault event: the variables that differ between the faulty run and its fault-free twin in the three
hours before the alarm. A link is TRUE if it is an effect in GRAPH, both variables changed in the stated direction,
and it can be reached from the variable on which the fault acts. Different valid chains are accepted.

Evidence F1        precision = cited values that are correct and belong to a variable of a true link;
                   recall    = variables on the chain to the alarmed load (and room, if it changed) that are cited.
Mechanism F1       precision = true links / stated links; recall = best covered chain from the fault to each target.
Physical score     share of passed checks: every link is a (at most two-step) effect with the right sign; every link
                   does not contradict the measurements; the chain starts where the named cause acts.
"""
import re

import networkx as nx
import numpy as np

UP, DOWN = "up", "down"
_Z = ("Cor", "Eas", "Nor", "Sou", "Wes")
# variable: (description, measured points, smallest relevant change in the unit of the points)
VARIABLES = {
    "building_1": {
        "reheat_valve": ("opening of the zone reheat valves", [f"hvac_oveZonAct{z}_yReaHea_u" for z in _Z], .05),
        "zone_supply_temperature": ("air temperature after the zone reheat coils", [f"hvac_reaZon{z}_TSup_y" for z in _Z], .5),
        "zone_heating_setpoint": ("heating setpoint of the zones", [f"hvac_oveZonSup{z}_TZonHeaSet_u" for z in _Z], .3),
        "zone_temperature": ("room air temperature", [f"hvac_reaZon{z}_TZon_y" for z in _Z], .3),
        "outdoor_air_damper": ("opening of the outdoor-air damper", ["hvac_oveAhu_yOA_u"], .05),
        "mixed_air_temperature": ("mixed-air temperature in the air handler", ["hvac_reaAhu_TMix_y"], .5),
        "supply_air_setpoint": ("supply-air temperature setpoint", ["hvac_oveAhu_TSupSet_u"], .3),
        "supply_air_temperature": ("supply-air temperature of the air handler", ["hvac_reaAhu_TSup_y"], .3),
        "cooling_valve": ("opening of the cooling-coil valve", ["hvac_oveAhu_yCoo_u"], .05),
        "duct_pressure_setpoint": ("supply duct static pressure setpoint", ["hvac_oveAhu_dpSet_u"], 10),
        "duct_pressure": ("supply duct static pressure", ["hvac_reaAhu_dp_sup_y"], 10),
        "supply_airflow": ("supply airflow", ["hvac_reaAhu_V_flow_sup_y"], .1),
        "fan_power": ("electric power of the supply fan", ["hvac_reaAhu_PFanSup_y"], 100),
        "heating_load": ("heating load of the building", ["heating_kw"], .5),
        "cooling_load": ("cooling load of the building", ["cooling_kw"], .5),
        "heat_pump_power": ("electric power of the heat pump", ["heaPum_reaPHeaPum_y"], 200),
        "chiller_power": ("electric power of the chiller", ["chi_reaPChi_y"], 200),
        "hvac_electricity": ("total HVAC electric power", ["hvac_electric_kw"], .3),
        "outdoor_temperature": ("outdoor air temperature", ["outdoor_temperature_c"], 1),
        "solar_radiation": ("global horizontal solar radiation", ["global_horizontal_solar_w_m2"], 50)},
    "building_2": {
        "room_setpoint": ("room temperature setpoint", ["oveTSet_u", "reaTSetHea_y"], .3),
        "room_temperature": ("room temperature", ["reaTZon_y"], .2),
        "compressor_output": ("modulation of the heat-pump compressor", ["oveHeaPumY_u"], .05),
        "heat_pump_power": ("electric power of the heat pump", ["reaPHeaPum_y"], 100),
        "heating_load": ("heat delivered by the heat pump", ["heating_kw", "reaQHeaPumCon_y"], .3),
        "supply_water_temperature": ("supply water temperature of the floor heating", ["reaTSup_y"], .5),
        "floor_heat": ("heat released by the floor to the room", ["reaQFloHea_y"], 200),
        "evaporator_fan": ("operation of the evaporator fan", ["oveFan_u"], .05),
        "evaporator_fan_power": ("electric power of the evaporator fan", ["reaPFan_y"], 50),
        "hvac_electricity": ("total HVAC electric power", ["hvac_electric_kw"], .15),
        "outdoor_temperature": ("outdoor air temperature", ["outdoor_temperature_c"], 1),
        "solar_radiation": ("global horizontal solar radiation", ["global_horizontal_solar_w_m2"], 50)}}
# (from, to): +1 same direction, -1 opposite, 0 depends on operation
GRAPH = {
    "building_1": {
        ("zone_heating_setpoint", "reheat_valve"): 1, ("reheat_valve", "zone_supply_temperature"): 1, ("reheat_valve", "heating_load"): 1,
        ("zone_supply_temperature", "zone_temperature"): 1, ("zone_heating_setpoint", "supply_air_setpoint"): 1, ("zone_heating_setpoint", "supply_airflow"): 1,
        ("zone_temperature", "reheat_valve"): -1, ("zone_temperature", "supply_airflow"): 0, ("zone_temperature", "duct_pressure_setpoint"): 0, ("zone_temperature", "supply_air_setpoint"): -1,
        ("outdoor_air_damper", "mixed_air_temperature"): 0, ("mixed_air_temperature", "heating_load"): -1, ("mixed_air_temperature", "cooling_load"): 1,
        ("mixed_air_temperature", "supply_air_temperature"): 1, ("supply_air_setpoint", "supply_air_temperature"): 1, ("supply_air_setpoint", "heating_load"): 1,
        ("supply_air_setpoint", "cooling_valve"): -1, ("supply_air_setpoint", "cooling_load"): -1, ("cooling_valve", "supply_air_temperature"): -1, ("cooling_valve", "cooling_load"): 1,
        ("supply_air_temperature", "zone_supply_temperature"): 1, ("supply_air_temperature", "zone_temperature"): 1, ("supply_air_temperature", "supply_airflow"): 1,
        ("supply_air_temperature", "reheat_valve"): -1, ("supply_air_temperature", "duct_pressure_setpoint"): 1, ("duct_pressure_setpoint", "duct_pressure"): 1,
        ("duct_pressure", "supply_airflow"): 1, ("duct_pressure", "fan_power"): 1, ("duct_pressure_setpoint", "fan_power"): 1, ("supply_airflow", "fan_power"): 1,
        ("supply_airflow", "duct_pressure_setpoint"): 1, ("supply_airflow", "cooling_load"): 1, ("supply_airflow", "heating_load"): 1, ("fan_power", "hvac_electricity"): 1,
        ("fan_power", "supply_air_temperature"): 1, ("heating_load", "heat_pump_power"): 1, ("heat_pump_power", "hvac_electricity"): 1, ("cooling_load", "chiller_power"): 1,
        ("chiller_power", "hvac_electricity"): 1, ("outdoor_temperature", "mixed_air_temperature"): 1, ("outdoor_temperature", "zone_temperature"): 1,
        ("outdoor_temperature", "heating_load"): -1, ("outdoor_temperature", "cooling_load"): 1, ("solar_radiation", "zone_temperature"): 1,
        ("solar_radiation", "cooling_load"): 1, ("solar_radiation", "heating_load"): -1},
    "building_2": {
        ("room_setpoint", "compressor_output"): 1, ("room_temperature", "compressor_output"): -1, ("compressor_output", "heat_pump_power"): 1,
        ("compressor_output", "heating_load"): 1, ("compressor_output", "evaporator_fan"): 1, ("evaporator_fan", "evaporator_fan_power"): 1,
        ("evaporator_fan_power", "hvac_electricity"): 1, ("heat_pump_power", "hvac_electricity"): 1, ("heating_load", "supply_water_temperature"): 1,
        ("heating_load", "floor_heat"): 1, ("supply_water_temperature", "floor_heat"): 1, ("floor_heat", "room_temperature"): 1,
        ("outdoor_temperature", "room_temperature"): 1, ("outdoor_temperature", "heating_load"): -1, ("solar_radiation", "room_temperature"): 1}}
ORIGIN = {"reheat_valve_stuck_open": "reheat_valve", "outdoor_air_damper_stuck_open": "outdoor_air_damper", "night_setback_not_active": "zone_heating_setpoint",
          "supply_air_setpoint_too_high": "supply_air_setpoint", "cooling_valve_stuck": "cooling_valve", "duct_pressure_setpoint_too_high": "duct_pressure_setpoint",
          "room_setpoint_too_high": "room_setpoint", "setback_not_active": "room_setpoint", "heat_pump_stuck_at_high_output": "compressor_output",
          "heat_pump_not_running": None, "evaporator_fan_always_on": "evaporator_fan", "chiller_not_running": "cooling_load", "circulation_pump_always_on": None}
LOAD_VAR = {"heating_kw": "heating_load", "cooling_kw": "cooling_load", "hvac_electric_kw": "hvac_electricity"}
ROOM = {"building_1": "zone_temperature", "building_2": "room_temperature"}
MAX_LINKS = 6


def origin(cause, building):
    if cause == "heat_pump_not_running":
        return "compressor_output" if building == "building_2" else "heating_load"
    return ORIGIN.get(cause)


def instruction(building):
    names = "\n".join(f"- {v}: {d}" for v, (d, _, _) in VARIABLES[building].items())
    return ('\nAlso add "mechanism": the physical chain from the primary cause to the alarmed load and to the room, as at most '
            f'{MAX_LINKS} links [{{"from": "<variable>", "from_change": "up" or "down", "to": "<variable>", "to_change": "up" or "down"}}]. '
            "One link is one direct physical effect; do not skip steps. Changes are relative to operation without the problem. "
            "For no_equipment_problem or insufficient_evidence give the links that explain the deviation, or []. Variables:\n" + names)


def links_error(report, building):
    m, names = report.get("mechanism"), VARIABLES[building]
    if not isinstance(m, list) or len(m) > MAX_LINKS:
        return f"mechanism must be a list of at most {MAX_LINKS} links"
    for x in m:
        if not isinstance(x, dict) or x.get("from") not in names or x.get("to") not in names or x.get("from") == x.get("to") \
                or {x.get("from_change"), x.get("to_change")} - {UP, DOWN}:
            return "every link needs from, to (names from the variable list) and from_change, to_change (up or down)"
    if not m and origin(report.get("primary_cause"), building):
        return "an equipment cause needs at least one link"
    return None


def _sign(x, tol):
    return 0 if not np.isfinite(x) or abs(x) < tol else (1 if x > 0 else -1)


def changes(building, difference):
    """difference(point) -> change of a point or None. The zone with the largest change speaks for all zones."""
    out = {}
    for v, (_, points, tol) in VARIABLES[building].items():
        d = [x for x in map(difference, points if building == "building_1" else points[:1]) if x is not None]
        out[v] = _sign(max(d, key=abs), tol) if d else None
    return out


def twin_changes(building, fault, normal, alarm_row):
    """fault, normal: hourly tables of a pair (raw points and *_kw loads); alarm_row: row in which the alarm was confirmed."""
    w = slice(max(0, alarm_row - 2), alarm_row + 1)

    def largest(p):
        """Change in the hour with the largest difference; a mean would hide effects while the plant is off in both runs."""
        if p not in fault or p not in normal:
            return None
        d = (fault[p] - normal[p]).iloc[w]
        return float(d.loc[d.abs().idxmax()])
    return changes(building, largest)


def usual_changes(event):
    n = len(event.data)
    a, b = event.label(n - 3), event.label(n - 1)

    def diff(p):
        if p not in event.points:
            return None
        x, u = event.compute(p, "mean", a, b), event.compute(p, "usual_mean", a, b)
        return None if x is None or u is None else x - u
    return changes(event.info["building"], diff)


def reference(building, cause, trigger, change):
    """True links of one fault event and the accepted chains per target."""
    start = origin(cause, building)
    g = nx.DiGraph()
    for (u, v), s in GRAPH[building].items():
        if change.get(u) and change.get(v) and (s == 0 or change[u] * change[v] == s):
            g.add_edge(u, v)
    if start not in g:
        return None
    g = g.subgraph({start} | nx.descendants(g, start)).copy()
    targets = [t for t in dict.fromkeys((LOAD_VAR[trigger], ROOM[building])) if t in g and t != start]
    chains = {t: [list(zip(p, p[1:])) for p in nx.all_simple_paths(g, start, t, cutoff=5)] for t in targets}
    chains = {t: c for t, c in chains.items() if c}
    return None if LOAD_VAR[trigger] not in chains else {"links": set(g.edges), "chains": chains, "change": change, "start": start}


def _f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _num(c):
    return 1 if c == UP else -1


def point_variable(building, point):
    base = re.sub(r"\.p(10|50|90)$", "", point)
    return next((v for v, (_, pts, _) in VARIABLES[building].items() if base in pts), None)


def mechanism_f1(report, ref):
    stated = {(x["from"], x["to"]): (_num(x["from_change"]), _num(x["to_change"])) for x in report["mechanism"]}
    good = {e for e, (a, b) in stated.items() if e in ref["links"] and (a, b) == (ref["change"][e[0]], ref["change"][e[1]])}
    p = len(good) / len(stated) if stated else 0.0
    r = float(np.mean([max(len(good & set(c)) / len(c) for c in chains) for chains in ref["chains"].values()]))
    return dict(mech_precision=p, mech_recall=r, mech_f1=_f1(p, r))


def evidence_f1(report, errors, ref, event):
    """errors: per observation the list of citation errors from report_check.check."""
    b = event.info["building"]
    relevant = {v for e in ref["links"] for v in e}
    visible = {point_variable(b, p) for p in event.points}
    needed = set()
    for chains in ref["chains"].values():           # shortest chain to each target
        needed |= {v for e in min(chains, key=lambda c: (len(c), c)) for v in e}
    needed &= visible
    cited = [point_variable(b, o["point"]) if not bad else None for o, bad in zip(report["observations"], errors)]
    p = float(np.mean([v in relevant for v in cited])) if cited else 0.0
    r = len(needed & set(cited)) / len(needed) if needed else 0.0
    return dict(ev_precision=p, ev_recall=r, ev_f1=_f1(p, r))


def physical_score(report, building, usual, twin=None):
    """Checks per link: effect with the right sign; not contradicted by measurements (nor, for faults, by the twin)."""
    s, checks = GRAPH[building], []
    nodes = VARIABLES[building]

    def ok_sign(u, v, prod):
        if (u, v) in s:
            return s[u, v] in (0, prod)
        two = [s[u, m] * s[m, v] for m in nodes if (u, m) in s and (m, v) in s]
        return any(t in (0, prod) for t in two)
    for x in report["mechanism"]:
        a, b = _num(x["from_change"]), _num(x["to_change"])
        checks.append(ok_sign(x["from"], x["to"], a * b))
        checks.append(all(any(d.get(v) in (None, 0, c) for d in (usual, twin) if d) for v, c in ((x["from"], a), (x["to"], b))))
    start = origin(report["primary_cause"], building)
    if start:
        checks.append(any(x["from"] == start for x in report["mechanism"]))
    return float(np.mean(checks)) if checks else np.nan
