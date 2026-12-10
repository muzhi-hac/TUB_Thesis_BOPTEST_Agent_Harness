# Fault injection plan (draft for discussion)

The provided runs use the embedded baseline controller with no overwritten signals, so they contain no anomalies. Anomaly labels will come from controlled fault injection, and the existing fault-free runs serve as the counterfactual.

## Mechanism

Every actuatable point of a BOPTEST emulator is an `Overwrite` block, i.e. a switch between the embedded controller's signal and an external value (Blum et al., 2021, Sec. 3.3). Through `/advance`, an external controller sends `<point>_u` (value) and `<point>_activate` (1 = use the external value; default 0 = embedded control). A fault is injected by sending `activate = 1` with a faulty `_u` at every control step (3600 s) inside the fault window, and nothing outside it. Only points that are actuatable in real buildings are exposed (Sec. 3.1), so every fault below corresponds to a physically plausible failure.

## Placement rules

1. Only in validation and test weeks; training weeks stay fault-free.
2. Each fault type appears once in a validation week (for tuning k, d, g) and once in a test week (for the final evaluation).
3. Duration 3 days = 72 steps, placed at the start of the week (validation: cycle days 14–16; test: cycle days 21–23), so the recovery period stays within the same block and never reaches the next training data.
4. Only in seasons where the affected load is active (checked against the fault-free run).
5. 9 of 13 validation weeks and 9 of 13 test weeks per building stay fault-free, to measure false alarms.

## Office (`multizone_office_simple_air`)

| ID | Fault | Point(s) | Faulty `_u` | Layer | Expected effect | Validation window | Test window |
|---|---|---|---|---|---|---|---|
| O1 | Core-zone reheat valve stuck open | `hvac_oveZonActCor_yReaHea` | 1.0 | actuator | heating ↑, core zone overheats | cycle 0, 15–17 Jan | cycle 12, 24–26 Dec |
| O2 | Outdoor-air damper stuck open | `hvac_oveAhu_yOA` | 1.0 | actuator | heating ↑ (cold outdoor air), fan/electric ↑ | cycle 1, 12–14 Feb | cycle 11, 26–28 Nov |
| O3 | Night setback disabled | `hvac_oveZonSup{Cor,Eas,Nor,Sou,Wes}_TZonHeaSet` | 293.15 K (occupied setpoint) at all hours | supervisory | heating ↑ at night | cycle 11, 19–21 Nov | cycle 1, 19–21 Feb |
| O4 | Supply-air temperature setpoint offset | `hvac_oveAhu_TSupSet` | baseline value + 3 K (from the fault-free run) | supervisory | cooling coil works less, zones warmer, reheat/cooling pattern changes | cycle 6, 2–4 Jul | cycle 8, 3–5 Sep |

Mean load in these windows in the fault-free run: heating 6.6–15.8 kW (O1–O3), cooling 20.4–23.1 kW (O4).

## Residential (`bestest_hydronic_heat_pump`)

| ID | Fault | Point | Faulty `_u` | Layer | Expected effect | Validation window | Test window |
|---|---|---|---|---|---|---|---|
| R1 | Zone setpoint offset | `oveTSet` | baseline value + 2 K | supervisory | heating ↑ | cycle 0, 15–17 Jan | cycle 12, 24–26 Dec |
| R2 | Heat pump stuck at full speed | `oveHeaPumY` | 1.0 | actuator | heating ↑, overheating | cycle 1, 12–14 Feb | cycle 11, 26–28 Nov |
| R3 | Heat pump failure (compressor off) | `oveHeaPumY` | 0.0 | actuator | heating → 0, zone temperature drops (negative deviation) | cycle 11, 19–21 Nov | cycle 1, 19–21 Feb |
| R4 | Setback disabled (hard case) | `oveTSet` | 294.35 K (occupied value) at all hours | supervisory | small heating ↑ — the baseline setback is only 0.7 K, so this tests the detection limit | cycle 10, 22–24 Oct | cycle 2, 19–21 Mar |

Mean heating load in these windows in the fault-free run: 2.2–4.6 kW.

## Labels and matching (to be fixed before any detection result is computed)

- Each fault produces one labelled event `[onset, onset + 72 h)`.
- A detected event counts as a hit if it overlaps the fault window or starts within 24 h after it ends (recovery).
- Detected events outside any fault window (+24 h) count as false alarms.
- Counterfactual impact per fault = faulty run − fault-free run, summed over the window and the recovery period.
- Fault names and windows are used only for evaluation and never appear in any LLM context (enforced by `context_builder.check_leaks`).

## Open questions for the meeting

1. Who generates the faulty runs (same BOPTEST version `1.0.0-dev`, same weather, same warm-up)? One run per building with all faults of the table, or one run per fault?
2. Are the fault types and magnitudes (+3 K, +2 K, stuck at 0/1) reasonable?
3. Residential R2: the circulation pump and evaporator fan follow the heat pump in the baseline logic — does overwriting `oveHeaPumY` alone keep them consistent, or must `ovePum` / `oveFan` be set too? To be checked in a short test run.
4. Offsets relative to the baseline (O4, R1) need the baseline `_u` value at each step; using the logged `*_u` columns of the fault-free run is proposed.
