"""Split a BOPTEST knowledge.json into the two LLM context files (proposal, WP2).

- data dictionary  -> given to ALL LLM conditions: what each column is (name,
  unit, short description), so numbers in the evidence carry meaning.
- building knowledge -> given ONLY to the knowledge-enriched condition:
  building geometry and use, HVAC topology, control rules, load composition.
- excluded from both: documentation URLs (`sources`), run settings (`run`:
  would reveal whether a run was overridden), case/run identifiers (they name
  the BOPTEST case and therefore the HVAC type), override activation points
  (`*_activate`: they hint at fault injection), forecast-only points.

The builder is building-agnostic: it never names a building, zone or column
explicitly; everything is read from knowledge.json and the CSV header.
`check_leaks` enforces that no fault/anomaly wording and no excluded section
ends up in either file.

CLI:  python 07_Code/src/context_builder.py   (writes 07_Code/contexts/<alias>/)
"""
import json
import re
from pathlib import Path

DERIVED_FEATURES = {
    "T_out_6h": ("degC", "Trailing 6 h mean of outdoor dry-bulb temperature"),
    "T_out_24h": ("degC", "Trailing 24 h mean of outdoor dry-bulb temperature"),
    "solar_6h": ("W/m2", "Trailing 6 h mean of global horizontal solar irradiance"),
    "hour": ("h", "Hour of day at the start of the hourly interval (0-23)"),
    "occupancy": ("people", "Number of occupants, summed over zones"),
    "heat_setpoint": ("K", "Lower comfort temperature bound, mean over zones"),
    "cool_setpoint": ("K", "Upper comfort temperature bound, mean over zones"),
}
WEATHER_DESCRIPTIONS = {
    "outdoor_temperature_c": "Outdoor dry-bulb temperature",
    "global_horizontal_solar_w_m2": "Global horizontal solar irradiance",
    "outdoor_relative_humidity_pct": "Outdoor relative humidity",
    "wind_speed_m_s": "Wind speed",
}
GENERIC_LOAD_DESCRIPTIONS = {
    "heating_kw": "Total heating thermal power delivered by the HVAC system",
    "cooling_kw": "Total cooling thermal power delivered by the HVAC system",
    "hvac_electric_kw": "Total HVAC electrical power",
}
FORBIDDEN_PATTERNS = [r"\bfault", r"\banomal", r"\binject", r"\boverrid", r"\boverwrit", r"_activate",
                      r"\blabel", r"https?://"]   # word starts: "default" must not match


def build_data_dictionary(k, csv_columns):
    """Column -> {unit, description} for every column that can appear as evidence."""
    pm, ts = k["point_metadata"], k["time_series"]
    cols = set(csv_columns)
    d = {"time": {"description": "Each row is the state at the END of a one-hour simulation step"}}
    entries = {}
    for name, desc in GENERIC_LOAD_DESCRIPTIONS.items():
        if ts["loads"].get(name):
            entries[name] = {"unit": ts.get("load_unit", "kW"), "description": desc}
    for name, spec in ts["weather"]["columns"].items():
        if name in cols:
            entries[name] = {"unit": spec["unit"], "description": WEATHER_DESCRIPTIONS.get(name, name)}
    for name in ts["schedules"]:
        meta = pm["forecast_points"].get(name, {})
        entries[name] = {"unit": meta.get("Unit"), "description": meta.get("Description")}
    for name in ts["measurements"]:
        if name.startswith("weaSta_") or name not in pm["measurements"]:
            continue                      # raw weather-station duplicates are not evidence
        meta = pm["measurements"][name]
        entries[name] = {"unit": meta.get("Unit"), "description": meta.get("Description")}
    for name in ts["applied_controls_returned_by_advance"]:
        meta = pm["inputs"].get(name, {})
        entries[name] = {"unit": meta.get("Unit"), "description": "Applied control signal: " + str(meta.get("Description")),
                         "min": meta.get("Minimum"), "max": meta.get("Maximum")}
    for name, (unit, desc) in DERIVED_FEATURES.items():
        entries[name] = {"unit": unit, "description": desc + " (model input)"}
    # Short model-input names for the weather columns (as they appear in SHAP output).
    from features import WEATHER
    for alias, col in WEATHER.items():
        if col in entries:
            entries[alias] = {"unit": entries[col]["unit"],
                              "description": entries[col]["description"] + f" (model input, = {col})"}
    d["columns"] = dict(sorted(entries.items()))
    return d


def build_building_knowledge(k):
    """Non-numerical building and HVAC knowledge for the enriched condition."""
    ts = k["time_series"]
    bp = json.loads(json.dumps(k["building_profile"]))         # deep copy
    for section in bp.values():
        if isinstance(section, dict):
            section.pop("source_section", None)
    loads = {}
    for name, spec in ts["loads"].items():
        if not spec:
            loads[name] = "not available in this building"
            continue
        parts = spec.get("watts") or [spec.get("flow"), spec.get("hot"), spec.get("cold")]
        formula = ts["direct_power_formula"] if "watts" in spec else ts["water_loop_formula"]
        loads[name] = {"meaning": spec["description"], "computed_from": parts, "formula": formula}
    return {"building": bp.get("building"), "hvac": bp.get("hvac"),
            "baseline_control": bp.get("baseline_control"), "load_composition": loads}


def check_leaks(ctx, extra_forbidden=()):
    """Raise ValueError if a context contains forbidden wording or excluded sections."""
    text = json.dumps(ctx).lower()
    hits = [p for p in list(FORBIDDEN_PATTERNS) + [re.escape(x.lower()) for x in extra_forbidden]
            if re.search(p, text)]
    if hits:
        raise ValueError(f"context leak: {hits}")
    return True


def build_contexts(knowledge, csv_columns):
    dd = build_data_dictionary(knowledge, csv_columns)
    bk = build_building_knowledge(knowledge)
    ids = [knowledge["case_id"], knowledge["run_id"]]
    check_leaks(dd, extra_forbidden=ids)
    check_leaks(bk, extra_forbidden=ids)
    return dd, bk


def main():
    repo = Path(__file__).resolve().parents[2]
    aliases = {"office_multizone_office_simple_air": "building_1",
               "residential_bestest_hydronic_heat_pump": "building_2"}
    for folder, alias in aliases.items():
        src = repo / "06_Data" / folder
        k = json.loads((src / "knowledge.json").read_text())
        header = (src / "timeseries.csv").open().readline().strip().split(",")
        dd, bk = build_contexts(k, header)
        out = repo / "07_Code" / "contexts" / alias
        out.mkdir(parents=True, exist_ok=True)
        (out / "data_dictionary.json").write_text(json.dumps(dd, indent=1, ensure_ascii=False))
        (out / "building_knowledge.json").write_text(json.dumps(bk, indent=1, ensure_ascii=False))
        print(alias, "columns:", len(dd["columns"]), "->", out)


if __name__ == "__main__":
    main()
