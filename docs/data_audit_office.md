# Data audit: BOPTEST office (multizone_office_simple_air), 19.11.2026

Data received from the supervising chair on 19.11.2026. Files are expected in `06_Data/office_multizone_office_simple_air/`.

## Files
| File | Content |
|---|---|
| `timeseries.csv` | 17,520 rows × 136 columns, hourly, 2 simulated years (365-day calendar, no 29 Feb), no missing values |
| `daily_load_summary.csv` | 730 rows, daily mean/peak of the three loads (exact daily aggregation of timeseries) |
| `knowledge.json` | Building, HVAC, control, run settings, column definitions and units |

## Building (from knowledge.json)
- Middle floor of a medium office in Chicago, 1,662.66 m², 5 zones (cor, nor, sou, eas, wes), WWR 0.33
- Single-duct VAV with terminal reheat; air-to-water heat pump (122 kW design) for AHU + reheat; air-cooled chiller (101 kW design)
- HVAC 06:00–19:00, occupied setpoints 20 °C heating / 24 °C cooling (unoccupied 12 / 30 °C)
- Weather: Chicago O'Hare TMY3; embedded baseline controller; no weather uncertainty; constant electricity price

## Column groups in timeseries.csv
- Time: `sim_time_s`, `timestamp_model_local`
- Loads (targets): `heating_kw`, `cooling_kw`, `hvac_electric_kw` (kW)
- Weather (clean): outdoor temperature, global horizontal solar, relative humidity, wind speed (+ raw `weaSta_*`)
- Schedules (known in advance): `Occupancy[zone]`, `LowerSetp/UpperSetp[zone]`, `InternalGains*[zone]`
- HVAC measurements: chiller/heat pump temperatures, flows, powers; AHU temperatures, flows, pressure; zone temperature, CO2, supply air, flow
- Applied control signals `*_u` (valves, fan, dampers, setpoints) — no `_activate` columns, i.e. no overrides

## Findings
1. **Year 2 replays year 1.** Aligned by `sim_time_s` (minus 365 days): weather and occupancy identical for all 8,760 hours; load correlation 0.9997 (heating), 1.0000 (cooling), 0.9998 (electric). Reason: one TMY3 year reused, fixed schedules, no uncertainty. Note: align by `sim_time_s`, not by date (2024 is a leap year in pandas). Check: `07_Code/data_audit/check_year_replay.py`.
2. **No anomalies.** Embedded baseline controller, never overridden → anomaly labels must come from fault injection.
3. **No weekly pattern.** Occupancy and setpoints identical every day (no weekends/holidays) → calendar features ≈ hour of day.
4. **Zero-inflated loads.** Heating ≈ 0 May–Oct (79 % of hours < 0.01 kW), cooling ≈ 0 Dec–Feb (72 %) → report metrics on active periods.
5. **Overlapping loads.** `hvac_electric_kw` = sum of HVAC component powers incl. heat pump and chiller → overlaps with heating/cooling.
6. **Realized weather only** (no forecasts) → known-weather assumption; forecasting test can add a forecast-error model.
7. Heating/cooling are thermal power from water loops: ρ·c·V̇·ΔT / 1000.

## Implications for the method
- Use one steady-state year (year 2) with blocked splits (4-week cycles), no day-of-year leakage across years.
- Model inputs: weather (+ rolling means), schedules, hour. HVAC measurements/control signals are not inputs, but evidence for the LLM (WP2/WP3).
- Fault injection via BOPTEST override points (e.g. AHU supply-air setpoint offset, stuck OA damper, reheat valve stuck open, disabled night setback); the fault-free replay year is the counterfactual.
