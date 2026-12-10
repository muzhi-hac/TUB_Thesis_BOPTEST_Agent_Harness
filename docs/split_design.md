# Train / validation / test split

Implemented in `07_Code/src/splits.py`, tested in `07_Code/tests/test_splits.py` (7 tests), visualised in `docs/figures/split_timeline.png`.

![Split timeline](figures/split_timeline.png)

## Why not "train on year 1, test on year 2"

Each BOPTEST test case ships one TMY weather year (Blum et al., 2021, Sec. 5). Two simulated years therefore replay the same weather and schedules, and year-2 loads correlate with year-1 loads at > 0.999 (office) and 0.95 (residential, phase shifts from the PI controller and floor inertia). Training on one year and testing on the other would leak. Only year 2 (rows 8760–17519, steady state) is used; year 1 is labelled `unused`.

## Layout

Year 2 = 52 weeks + 24 h = 13 cycles of 28 days + 1 day. Every cycle has the same layout and starts on a Tuesday (BOPTEST day 0 is a Monday; year 2 starts on day 365).

| Day within cycle | Label | Role |
|---|---|---|
| 0 | buffer (C) | separates the previous test week from training |
| 1–12 | train | |
| 13 | buffer (A) | train → validation |
| 14–19 | val | |
| 20 | buffer (B) | validation → test |
| 21–27 | test | complete calendar week (Tue–Mon) |
| last day of year 2 | buffer | trailing buffer after the last test week |

Day is computed from `sim_time_s`, not from the timestamp column: each row is the state at the **end** of a 3600 s control step, so `day = (sim_time_s − 3600) // 86400`. (The `timestamp_model_local` weekdays are shifted by one day relative to the BOPTEST calendar.)

## Hours

| Set | Per cycle | Year 2 | Share of usable hours |
|---|---|---|---|
| train | 288 | 3744 | 48 % |
| val | 144 | 1872 | 24 % |
| test | 168 | 2184 | 28 % |
| buffer | 72 | 936 + 24 | – |

Identical for both buildings (same time axis). Each weekday appears exactly 312 h in the test set, and every month contains train, validation and test days.

## Design decisions

1. **A 24 h buffer at every boundary where the data role changes.** Adjacent hours are strongly correlated (residential heating: lag-1 h autocorrelation 0.90, lag-12 h 0.23). Leakage into validation would make validation errors too small, so the conformal correction calibrated there would be too small and test coverage would fall below nominal. The test→train boundary also needs a buffer: the model maps weather and time to load and is not causal in time, so training hours right after a test week leak as well. 24 h covers the short-term persistence and equals the longest feature window (24 h rolling mean).
2. **Buffers are taken from the training side where possible** (training is the largest set, and the other training week still contains the same weekday). At the val→test boundary the buffer is taken from the end of the validation week so that every test week stays complete. Cost: validation weeks contain no Mondays. Checked: after calibration, active-hour test coverage on Mondays is 81–88 %, not below other weekdays (see `07_Code/experiments/results/lightgbm_2026-12-10_summary.md`).
3. **Same layout for all 13 cycles**, including the leading buffer of cycle 1 (not strictly needed since year 1 is unused) — simpler code, 24 h cost.
4. **The remaining 24 h are discarded** as the trailing buffer of the last test week.
5. **Rejected alternative: train / val / train / test.** It keeps validation complete, but its four buffers fall on Tuesdays and Mondays only, so training would contain no Mondays or Tuesdays at all.

## Fault injection (planned)

Faults will be injected only into validation and test weeks (training stays fault-free), at the start of a week so that the recovery period stays inside the same block. Some validation and test weeks stay fault-free to measure false alarms.
