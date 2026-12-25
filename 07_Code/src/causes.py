"""Closed list of primary causes per building (WP2 and WP3, same list for every condition).

The list contains causes that are simulated, causes that are not, and two non-equipment
answers, so its content does not reveal which causes occur. `LABEL_OF` maps simulation ids
to causes; it is used for scoring only and is never shown to a model.
"""
NONE, UNSURE = "no_equipment_problem", "insufficient_evidence"

_COMMON = {
    NONE: "The deviation is normal operation, weather, schedule or prediction error.",
    UNSURE: "The available evidence does not support one primary cause.",
}
CAUSES = {
    "building_1": {
        "reheat_valve_stuck_open": "A zone reheat valve stays open regardless of heating demand.",
        "outdoor_air_damper_stuck_open": "The outdoor-air damper stays open regardless of the economizer command.",
        "night_setback_not_active": "Zones are kept at the occupied heating setpoint during unoccupied hours.",
        "supply_air_setpoint_too_high": "The air-handler supply-air temperature setpoint is higher than usual.",
        "cooling_valve_stuck": "The cooling-coil valve stays at one position regardless of cooling demand.",
        "duct_pressure_setpoint_too_high": "The supply duct static pressure setpoint is higher than usual.",
        "heat_pump_not_running": "The heat pump gives no heat although there is demand.",
        "chiller_not_running": "The chiller gives no cooling although there is demand.",
        **_COMMON},
    "building_2": {
        "room_setpoint_too_high": "The room temperature setpoint is above its usual value for this hour, also in occupied hours.",
        "setback_not_active": "The room setpoint stays at the occupied value during unoccupied hours.",
        "heat_pump_stuck_at_high_output": "The compressor runs at high speed regardless of demand.",
        "heat_pump_not_running": "The compressor stays off although there is demand.",
        "evaporator_fan_always_on": "The evaporator fan runs while the compressor is off.",
        "circulation_pump_always_on": "The circulation pump runs while the compressor is off.",
        **_COMMON},
}
LABEL_OF = {
    "O1": "reheat_valve_stuck_open", "O2": "outdoor_air_damper_stuck_open", "O3": "night_setback_not_active",
    "O4": "supply_air_setpoint_too_high", "O5": "cooling_valve_stuck",
    "O6": "duct_pressure_setpoint_too_high", "R5": "evaporator_fan_always_on", "R1": "room_setpoint_too_high", "R2": "heat_pump_stuck_at_high_output",
    "R3": "heat_pump_not_running", "R4": "setback_not_active", "clean": NONE,
}
