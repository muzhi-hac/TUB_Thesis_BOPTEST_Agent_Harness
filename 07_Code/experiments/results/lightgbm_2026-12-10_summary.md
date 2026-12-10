# LightGBM quantile baseline under the blocked split, with CQR (10.12.2026)

Script: `07_Code/experiments/run_lightgbm.py` (features `07_Code/src/features.py`, metrics `metrics.py`, calibration `calibration.py`, split `splits.py`). Full table incl. all variants: `lightgbm_2026-12-10.md` / `.csv`; fitted corrections and environment: `.json`.

- Training on `train` (3744 h), CQR fitted on `val` (1872 h), all numbers on `test` (2184 h), year 2 only.
- Features: weather (4), 6 h / 24 h rolling outdoor temperature, 6 h rolling solar, hour of day, total occupancy, mean heating / cooling comfort bounds. No load lags, no HVAC signals.
- Models: one LightGBM per quantile (P10, P50, P90), 400 trees, fixed seed, deterministic mode. Crossing quantiles sorted, predictions clipped at 0.
- Active = true load > 0.5 kW (reporting stratification only; fixed threshold is an open decision).
- Data cleaning: residential `heating_kw` contains −6·10⁻¹⁵ kW floating-point noise when the heat pump is off (4710 h); loads are clipped at 0.

## Results (test set; coverage, misses and active share in %, MAE and width in kW)

| Building | Load | Calibration | MAE | CV(RMSE) active | Coverage all | Coverage active | Coverage inactive | Active misses above P90 | Active misses below P10 | Mean width active | Active share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| office | heating | none | 1.17 | 40.6 | 63.6 | 61.0 | 64.2 | 29.1 | 9.9 | 14.15 | 18.5 |
| office | heating | CQR global | 1.17 | 40.6 | 78.2 | 61.2 | 82.1 | 29.1 | 9.6 | 14.15 | 18.5 |
| office | heating | **CQR grouped** | 1.17 | 40.6 | 80.9 | **76.0** | 82.0 | 16.0 | 7.9 | 16.93 | 18.5 |
| office | cooling | none | 0.88 | 13.1 | 75.1 | 65.0 | 79.2 | 26.4 | 8.6 | 10.43 | 28.7 |
| office | cooling | CQR global | 0.88 | 13.1 | 82.6 | 65.0 | 89.6 | 26.4 | 8.6 | 10.43 | 28.7 |
| office | cooling | **CQR grouped** | 0.88 | 13.1 | 83.1 | **86.3** | 81.8 | 8.8 | 5.0 | 13.24 | 28.7 |
| office | HVAC electric | none | 0.92 | 34.2 | 70.1 | 62.6 | 76.9 | 26.4 | 11.0 | 4.76 | 47.9 |
| office | HVAC electric | CQR global | 0.92 | 34.2 | 81.5 | 66.8 | 95.0 | 23.5 | 9.7 | 4.92 | 47.9 |
| office | HVAC electric | **CQR grouped** | 0.92 | 34.2 | 83.0 | **82.8** | 83.1 | 11.3 | 5.9 | 6.04 | 47.9 |
| residential | heating | none | 0.54 | 34.4 | 81.5 | 64.3 | 94.3 | 29.9 | 5.8 | 2.45 | 42.7 |
| residential | heating | CQR global | 0.54 | 34.4 | 81.5 | 64.3 | 94.3 | 29.9 | 5.8 | 2.45 | 42.7 |
| residential | heating | **CQR grouped** | 0.54 | 34.4 | 88.3 | **77.8** | 96.1 | 19.6 | 2.6 | 2.86 | 42.7 |
| residential | HVAC electric | none | 0.26 | 32.8 | 82.7 | 65.2 | 95.8 | 30.9 | 3.9 | 0.87 | 42.7 |
| residential | HVAC electric | CQR global | 0.26 | 32.8 | 82.7 | 65.2 | 95.8 | 30.9 | 3.9 | 0.87 | 42.7 |
| residential | HVAC electric | **CQR grouped** | 0.26 | 32.8 | 87.6 | **76.3** | 96.0 | 20.5 | 3.2 | 0.93 | 42.7 |

CQR global = one symmetric correction for all hours. CQR grouped = lower and upper sides calibrated separately, and separately for hours the model *predicts* as active (P50 > 0.5 kW) vs. inactive. An asymmetric global variant is in the full table and behaves like the global one.

## Findings

1. **Uncalibrated intervals under-cover active hours in every case (61–65 % vs. nominal 80 %).** Overall coverage looks acceptable for the residential building (81–83 %) only because inactive hours (exact zeros) are trivially covered — overall coverage hides the problem.
2. **Misses are asymmetric: 26–31 % of active hours lie above P90, only 4–11 % below P10.** The model underestimates peaks.
3. **Global CQR does not help active hours.** The fitted correction is 0–0.08 kW, because inactive hours dominate the validation set and their errors are tiny. Calibration has the same problem as the overall coverage metric.
4. **Grouped, asymmetric CQR fixes most of it:** active coverage rises to 76–86 %. The upper correction is larger than the lower one (office heating +2.36 kW vs. +0.56 kW). Groups are defined by the prediction, so the rule is usable at test time and in detection.
5. **No Monday penalty from the split.** Validation weeks contain no Mondays, but after grouped CQR the active-hour test coverage on Mondays is 81–88 % across all five loads, i.e. not below the other weekdays (per-weekday values range 53–90 % and are noisy: 13 test days per weekday).
6. Remaining gap to 80 % in three cases is expected: groups are defined by predicted activity but evaluated by true activity, and validation and test weeks differ in weather.

## Open points for discussion

- Active threshold: a fixed 0.5 kW is 0.6 % of the office heating peak (81.9 kW) but 4.5 % of the residential one (11.0 kW). Fixed vs. relative threshold?
- Whether to calibrate per group (as above) or to model zero-inflation explicitly (e.g. classifier for on/off + quantile model for the magnitude).
