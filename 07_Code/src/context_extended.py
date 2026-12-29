"""Extended building knowledge (WP2 option, to be decided with the supervisor).

knowledge.json contains only one sentence of control logic and no schedule. The
official BOPTEST test-case documentation adds schedules, setpoint offsets and the
full baseline control sequences. This module merges those documented facts into
an extended building-knowledge file per building, so both variants can be compared:

    building_knowledge.json           (from knowledge.json only)
    building_knowledge_extended.json  (+ documented schedules and control rules)

Sources (paraphrased; not copied into the context files):
  https://ibpsa.github.io/project1-boptest/docs-testcases/bestest_hydronic_heat_pump/index.html
  https://ibpsa.github.io/project1-boptest/docs-testcases/multizone_office_simple_air/index.html
Only building, schedule and control facts are added; nothing about control-signal
overriding or faults. check_leaks runs on the result.
"""
import json
from pathlib import Path

from context_builder import check_leaks

REPO = Path(__file__).resolve().parents[2]

EXTRA = {
    "building_2": {
        "occupancy_schedule": {
            "occupants": 5,
            "weekdays": "occupied before 07:00 and after 20:00; nobody at home 07:00-20:00",
            "weekends": "occupied all day",
            "internal_gains": "occupants only; no lighting or equipment gains",
        },
        "comfort_bounds": {
            "meaning": "LowerSetp / UpperSetp are comfort bounds of the operative temperature, used to judge comfort; they are not the controller's target",
            "lower_occupied_c": 21, "lower_unoccupied_c": 15, "upper_occupied_c": 24, "upper_unoccupied_c": 30,
        },
        "baseline_control_detail": [
            "A PI controller modulates the heat pump compressor (signal 0-1) to track the zone operative temperature setpoint.",
            "Controller setpoint = lower comfort bound + 0.2 K when occupied (21.2 degC) and + 5.5 K when unoccupied (20.5 degC).",
            "The large unoccupied offset keeps the setback shallow (0.7 K) because the floor heating reacts slowly; the heat pump therefore also runs on weekdays during the day whenever the zone falls below 20.5 degC.",
            "The floor-heating circulation pump and the evaporator fan switch on only while the heat pump modulation signal is above 0.",
            "No cooling, no ventilation system, no shading.",
        ],
        "thermal_behaviour": "Hydronic floor heating embedded in a concrete screed: large thermal mass, slow response; heat stored during occupied periods is released for hours afterwards.",
    },
    "building_1": {
        "occupancy_schedule": {
            "hvac_occupied_period": "06:00-19:00 every day (no weekday/weekend difference)",
            "design_occupancy_people_per_m2": 0.05,
            "internal_gains": "lighting, plug loads and people, 20 W/m2 at design, following the occupancy schedule",
        },
        "zone_setpoints_by_mode_c": {
            "occupied": {"heating": 20, "cooling": 24},
            "unoccupied_off_or_night_setback_or_setup": {"heating": 12, "cooling": 30},
            "warm_up_within_30_min_before_occupancy": {"heating": 20, "cooling": 30},
            "pre_cool_within_30_min_before_occupancy": {"heating": 12, "cooling": 24},
        },
        "baseline_control_detail": [
            "Operating mode is set by schedule (ASHRAE 2006 VAV sequence): occupied 06:00-19:00, otherwise unoccupied off, night setback (if a zone falls below 12 degC), night set-up (if a zone exceeds 30 degC), warm-up or pre-cool in the 30 minutes before occupancy.",
            "Supply fan runs in occupied, night setback, night set-up, warm-up and pre-cool modes; off in unoccupied-off mode.",
            "AHU supply air temperature setpoint: 12 degC in occupied and pre-cool modes; 35 degC in night setback, night set-up and warm-up modes.",
            "One PI loop maps the supply-air temperature error to heating coil valve, cooling coil valve and outdoor-air damper in sequence; the economizer is active only when outdoor air is colder than return air (occupied, night set-up, pre-cool).",
            "Minimum outdoor air only in occupied mode; the minimum outdoor-air damper position falls from 0.47 at 44 % fan speed to 0.32 at full speed.",
            "Each zone box uses dual-maximum logic: one PI loop sets the damper airflow for cooling, another the reheat valve for heating; in heating the airflow goes to its heating maximum.",
            "Duct static pressure setpoint is reset so that the most open zone damper sits at 90 %; fan speed tracks that pressure.",
            "Freeze protection: if mixed air falls below 3 degC the heating coil valve opens fully.",
        ],
        "zones_m2": {"core": 984.7, "north": 207.6, "south": 207.6, "east": 131.4, "west": 131.4},
        "plant": "Air-to-water heat pump supplies 45 degC water to the AHU heating coil and all reheat coils; air-cooled chiller supplies 6 degC water to the cooling coil.",
    },
}


def build(alias):
    base = json.loads((REPO / "07_Code" / "contexts" / alias / "building_knowledge.json").read_text())
    ext = {**base, **EXTRA[alias]}
    check_leaks(ext)
    out = REPO / "07_Code" / "contexts" / alias / "building_knowledge_extended.json"
    out.write_text(json.dumps(ext, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    for a in EXTRA:
        print(build(a))
