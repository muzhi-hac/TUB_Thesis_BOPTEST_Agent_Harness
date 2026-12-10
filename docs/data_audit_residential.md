# Data audit: BOPTEST residential (`bestest_hydronic_heat_pump`), 26.11.2026

Data unpacked from `residential_two_years.zip` (dated 24.11.2026). Files are in `06_Data/residential_bestest_hydronic_heat_pump/`.

## Files
| File | Content |
|---|---|
| `timeseries.csv` | 17,520 rows × 57 columns, hourly, 2 simulated years (365-day calendar, no 29 Feb, `2024-01-01T01:00:00` → `2026-01-01T00:00:00`), no missing values except `cooling_kw` (100% empty) |
| `daily_load_summary.csv` | 730 rows × 13 columns, daily mean/peak of the loads (`cooling_kw` empty) |
| `knowledge.json` | Building, HVAC, baseline control rule, run settings, column definitions and units |

## Building (from `knowledge.json`)
- Single thermal zone representing a residential dwelling in Brussels, 192 m² (12 m × 16 m), zone height 2.7 m, south window area 24 m²
- Hydronic floor heating powered by a modulating air-to-water heat pump (15 kW nominal heating capacity); **no active cooling** (`active_cooling: false`)
- Baseline control: PI controller modulates the heat pump compressor to track the zone operative temperature setpoint; circulation pump and evaporator fan operate with the heat pump
- Occupied setpoints: 21 °C heating / 24 °C cooling (unoccupied setback: 15 °C / 30 °C; stored in Kelvin in `LowerSetp[1]` / `UpperSetp[1]`)
- Run settings: `boptest_version: 1.0.0-dev`, `warmup_s: 604800` (`effective_warmup_s: 0`), `step_s: 3600`, embedded baseline controller, constant electricity price, no weather uncertainty

## Column groups in `timeseries.csv`
- Time & IDs: `case_id`, `run_id`, `sim_time_s`, `timestamp_model_local`
- Loads (targets): `heating_kw`, `cooling_kw` (**all NaN/empty**), `hvac_electric_kw` (kW)
- Weather (clean): `outdoor_temperature_c`, `global_horizontal_solar_w_m2`, `outdoor_relative_humidity_pct`, `wind_speed_m_s` (+ 23 raw `weaSta_*` columns)
- Schedules (known in advance): `Occupancy[1]`, `LowerSetp[1]`, `UpperSetp[1]`, `InternalGainsCon[1]`, `InternalGainsLat[1]`, `InternalGainsRad[1]`
- HVAC & zone measurements (13 cols): `reaTZon_y`, `reaCO2RooAir_y`, `reaTSetHea_y`, `reaTSetCoo_y`, `reaTSup_y`, `reaTRet_y`, `reaQHeaPumCon_y`, `reaQHeaPumEva_y`, `reaQFloHea_y`, `reaPHeaPum_y`, `reaPPumEmi_y`, `reaPFan_y`, `reaCOP_y`
- Applied control signals (4 cols): `oveFan_u`, `oveHeaPumY_u`, `ovePum_u`, `oveTSet_u` — no `_activate` columns (no overrides)

## Findings
1. **No active cooling (`cooling_kw` 100% empty).** All 17,520 entries of `cooling_kw` are empty because `bestest_hydronic_heat_pump` is a heating-only dwelling. The shared pipeline must automatically skip empty/unavailable target columns rather than hardcoding 3 loads (residential evaluates 2 targets: `heating_kw`, `hvac_electric_kw`).
2. **Year 2 replays Year 1 weather and schedules.** Aligned by `sim_time_s` (offset 8,760 h): `outdoor_temperature_c`, `Occupancy[1]`, and `LowerSetp[1]` are 100% identical (`corr = 1.00000`, `MAE = 0.0000`). Loads correlate slightly below 1.0 (`heating_kw` `corr = 0.9463`, `MAE = 0.232 kW`; `hvac_electric_kw` `corr = 0.9589`, `MAE = 0.078 kW`; `reaTZon_y` `corr = 0.9949`) due to PI compressor modulation / hydronic floor thermal inertia phase differences rather than new weather. Training on Year 1 and testing on Year 2 would still severely leak.
3. **No anomalies.** Embedded baseline controller, never overridden → anomaly labels must come from fault injection (same as office).
4. **Clear weekly (weekday vs. weekend) pattern.** Unlike the office case (identical every day), `Occupancy[1]` ∈ {0, 5} and `LowerSetp[1]` ∈ {15 °C, 21 °C} follow a 5-day weekday / 2-day weekend schedule (weekends occupied 24 h at 21 °C; weekdays occupied 12 h with 15 °C setback). Keeping `Occupancy` and `LowerSetp`/`UpperSetp` in the shared feature set captures this automatically.
5. **Zero-inflated seasonal loads (54.0% near-zero).** In Year 2, both `heating_kw` (mean 2.01 kW, peak 10.97 kW) and `hvac_electric_kw` (mean 1.01 kW, peak 3.64 kW) are `< 0.01 kW` in 54.0% of hours (July active share 1.7%, Dec–Jan 88–91%). Report active-period metrics (`> 0.5 kW` covers 46.0% of hours) alongside full-year metrics.
6. **Exact load definitions & strong overlap.**
   - `heating_kw == reaQHeaPumCon_y / 1000` (exact, max diff `0.000000`; heat pump condenser thermal output, distinct from floor emission `reaQFloHea_y`).
   - `hvac_electric_kw == (reaPHeaPum_y + reaPPumEmi_y + reaPFan_y) / 1000` (exact, max diff `0.000000`).
   - Mean active COP (`heating_kw > 0.5 kW`) is `2.48`; `heating_kw` and `hvac_electric_kw` are strongly coupled through the heat pump.
7. **Realized weather only.** Same as office — detection uses realized weather; forecasting test requires a weather forecast-error model.
8. **Shallow controller setback (`oveTSet_u` vs. `LowerSetp[1]`).** `LowerSetp[1]` (15 °C unoccupied / 21 °C occupied) is only the thermal comfort boundary, **not** the PI controller's actual tracking target. The embedded baseline controller tracks `oveTSet_u` = **20.5 °C** (unoccupied) / **21.2 °C** (occupied) — a shallow 0.7 °C setback designed to prevent severe evening comfort violations given the high thermal inertia of hydronic floor heating. Consequently, during daytime setback (e.g., 2025-01-14 09:00–13:00), the heat pump legitimately runs at 1.7–3.5 kW whenever `reaTZon_y` drops below 20.5 °C (and shuts off to 0 kW whenever `reaTZon_y > 20.5 °C`). **WP2/WP3 insight:** an LLM seeing only `LowerSetp[1] = 15 °C` and `reaTZon_y ≈ 20.4 °C` without knowing this shallow-setback control logic could falsely diagnose normal daytime heating as a fault.

## Differences vs. Office (`multizone_office_simple_air`) & Implications for the Method
| Aspect | Office | Residential | Pipeline Implication |
|---|---|---|---|
| Targets | 3 (`heating`, `cooling`, `hvac_electric`) | 2 (`heating`, `hvac_electric`; `cooling` NaN) | Auto-detect available non-empty targets per building |
| Zones / Schedule cols | 5 zones (`[cor]`, `[nor]`, ...) | 1 zone (`[1]`) | Feature builder must aggregate `Occupancy[*]` and read zone setpoint generically |
| Weekly pattern | None (every day identical) | Strong weekday vs. weekend | Include schedule signals (`Occupancy`, `LowerSetp`, `UpperSetp`) + hour of day |
| Thermal dynamics | Air-based VAV (faster response) | Hydronic floor heating (high thermal inertia) | 6 h / 24 h outdoor temp rolling means and 24 h LSTM window are especially valuable here |
| Candidate fault overrides | AHU supply-air setpoint, OA damper, reheat valve, night setback | `oveTSet_u` (setpoint offset), `oveHeaPumY_u` (heat pump modulation stuck/forced), `ovePum_u` (circulation pump stuck), `oveFan_u` | Define building-specific BOPTEST override fault catalog with identical evaluation interface |

- Use **Year 2** with the same **4-week blocked splits** (2w train / 1w val / 1w test + 24 h buffers) as the office dataset.
- Keep HVAC measurements (`rea*`) and applied controls (`ove*_u`) out of WP1 model inputs; expose them as diagnostic evidence in WP2 and WP3.
