# Building energy forecasting, anomaly detection and LLM explanations on BOPTEST

Master's thesis (M.Sc. Informatik, TU Berlin), Zeyu Wang.
Research proposal: [`docs/proposal/Research_Proposal_Zeyu_Wang_v4.pdf`](docs/proposal/Research_Proposal_Zeyu_Wang_v4.pdf)

| Work package | Comparison |
|---|---|
| WP1 | One base model per building and load (linear QR, LightGBM, MLP, LSTM) used for both 24 h forecasting and event-level anomaly detection; accuracy, interval quality and computational cost |
| WP2 | LLM explanations with SHAP-only evidence vs. SHAP + non-numerical building knowledge |
| WP3 | Fixed query sequence (T0) vs. an LLM agent that chooses its own queries (T1), with the same budget |

## Status

**29 December 2026:** [WP2 and WP3 development results](docs/development-results.md) · [100-call API diagnostic](07_Code/experiments/relay_diagnostic_20261229/README.md). No held-out results are reported.

**Meeting 14 December 2026:** brief [`docs/meeting_2026-12-14/WP1_Brief_EN.pdf`](docs/meeting_2026-12-14/WP1_Brief_EN.pdf) (Chinese version: [`WP1_Brief_CN.pdf`](docs/meeting_2026-12-14/WP1_Brief_CN.pdf)). Meeting notes: [`Meeting_Notes_CN.md`](docs/meeting_2026-12-14/Meeting_Notes_CN.md) (Chinese). All WP1 numbers are development results on validation data; no blind test has been scored.

### Month 1 – data preparation

- [x] Data audits, office and residential → [`docs/data_audit_office.md`](docs/data_audit_office.md), [`docs/data_audit_residential.md`](docs/data_audit_residential.md)
- [x] Blocked split on year 2 (year 2 replays year 1): 13 × 28-day cycles, 24 h buffers → [`docs/split_design.md`](docs/split_design.md), `07_Code/src/splits.py`
- [x] Context split: data dictionary vs. building knowledge, with leak check → [`docs/context_split.md`](docs/context_split.md)
- [x] Fault injection plan via BOPTEST override points → [`docs/fault_injection_plan.md`](docs/fault_injection_plan.md)
- [x] Local BOPTEST (1.0.0-dev) reproduces the chair data → [`07_Code/boptest/REPRODUCTION.md`](07_Code/boptest/REPRODUCTION.md)

### Month 2 – WP1 (development run, 12 December)

- [x] Four model families (linear QR, LightGBM, MLP, LSTM) + seasonal-naive reference, 11 weather / time / schedule features, no load lags or equipment signals → `07_Code/src/models.py`, `features.py`
- [x] Training-only hyperparameter search (160 configurations), 3 seeds per family and load (60 fits) → `07_Code/experiments/retune_dev.py`
- [x] Separate grouped, asymmetric interval calibration for forecasting (simulated BOPTEST forecast error) and monitoring (measured weather) → `07_Code/src/calibration.py`, `forecast_error.py`
- [x] Event detection (deviation threshold, persistence, merge gap) with a clean false-alarm budget → `07_Code/src/detection.py`
- [x] Eight paired BOPTEST interventions (O1–O4 office, R1–R4 residential): same start and weather, 7-day warm-up, 72 h fault, 24 h recovery → `07_Code/boptest/dev_pairs.py`
- [x] Results tables → [`07_Code/experiments/results/dev_v2/`](07_Code/experiments/results/dev_v2/README.md)

| Family | Skill (5 loads) | Equal buildings | Worst clean FA/day | Calibrated coverage (active) | R3 first alarm, h (3 seeds) |
|---|---|---|---|---|---|
| MLP | 0.5704 | 0.5423 | 0.0128 | 78.2% | 40 / 6 / 6 |
| LSTM | 0.5573 | 0.5346 | 0.0128 | 77.3% | 2 / 6 / 6 |
| LightGBM | 0.5559 | 0.5374 | 0.0128 | 77.9% | 1 / 2 / 3 |
| Linear QR | −0.0255 | 0.0145 | 0.0256 | 80.7% (width ≈ 21 kW) | 84 (recovery only) |

Skill = 1 − pinball loss / seasonal-naive pinball loss, validation data. Provisional candidate under the pre-set rule: MLP, with LightGBM kept as comparison.

This run used 11 inputs without load history. It is superseded by the 24-hour setting below.

### WP1 with the common 24-hour history (development run, 25 December)

- [x] All four families read load, outdoor temperature and solar radiation of the previous 24 hours plus hour and scheduled occupancy; they predict the next hour → `07_Code/experiments/wp1_compare.py`
- [x] 14 more paired simulations: a second date for each intervention and three new faults (cooling valve stuck, duct pressure setpoint too high, evaporator fan always on) → `07_Code/boptest/dev_pairs_ext.py`
- [x] Provisional family per building with a written rule → `07_Code/experiments/wp1_select.py`
- [x] Multi-class classifier reference (random forest, logistic regression) with whole 28-day cycles held out → `07_Code/experiments/fault_classifier.py`
- [x] Results tables → [`07_Code/wp1/`](07_Code/wp1/README.md)

| Family | Skill (5 loads) | Coverage P10–P90, active | Office: sensitivity / specificity / F1 | Residential: sensitivity / specificity / F1 |
|---|---|---|---|---|
| LightGBM | 0.78 | 81% | 0.97 / 0.41 / 0.80 | 0.83 / 0.67 / 0.80 |
| MLP | 0.79 | 80% | 0.89 / 0.56 / 0.80 | 0.90 / 0.48 / 0.79 |
| LSTM | 0.80 | 81% | 0.97 / 0.59 / 0.85 | 0.80 / 0.48 / 0.74 |
| Linear QR | 0.65 | 81% | 0.75 / 0.67 / 0.75 | 0.60 / 0.71 / 0.67 |

Detection is counted in 96-hour windows (any load of the building): 12 fault and 9 fault-free windows in the office, 10 and 7 in the dwelling. LightGBM is the provisional choice in both buildings. In the office the LSTM has a higher F1, but a bootstrap over cycles cannot separate the two, and the rule then prefers the family with exact tree SHAP. The rule was written after seeing development results and has to be frozen before any test.

Ablation: recent load values lower the prediction error, but in the dwelling they also bring more alarms in fault-free windows. The 24-hour history stays the common setting.

These are development results on validation cycles. The test weeks have not been used.

**Open**
- [ ] Blind physical test set and final model lock
- [ ] Cost measurements for the 24-hour setting
- [ ] Data audit, third building (if needed)

### Explanation and agent development

- [x] WP2: [SHAP, building knowledge and full control knowledge](07_Code/wp2/metrics_dev/mixed_full/summary.csv)
- [x] WP3: [fixed vs. adaptive queries](07_Code/wp3/t0_t1/dev_v2_full/summary.csv) and [tool definitions](07_Code/wp3/TOOLS.md)
- [x] Request auditing and offline tests
- [ ] Held-out evaluation
- [ ] Thesis writing

![Split timeline](docs/figures/split_timeline.png)

## Repository layout

| Path | Content |
|---|---|
| `06_Data/` | BOPTEST data from the chair (**not included**, see `06_Data/README.md`) |
| `07_Code/src/` | Pipeline code: `splits.py`, `features.py`, `forecast_error.py`, `models.py`, `metrics.py`, `calibration.py`, `detection.py`, `synthetic_faults.py`, `wp1_bundle.py`, `context_builder.py` |
| `07_Code/contexts/` | Generated LLM context files per building |
| `07_Code/experiments/` | Experiment scripts and results |
| `07_Code/wp1/` | WP1 results with the 24-hour history and the classifier reference |
| `07_Code/boptest/` | BOPTEST reproduction check and paired fault runs |
| `07_Code/tests/` | Offline and data-dependent tests |
| `07_Code/data_audit/` | Audit scripts |
| `07_Code/baseline/` | First LightGBM quantile baseline |
| `07_Code/plots/` | Figure scripts |
| `docs/` | Audit reports, split design, figures, proposal, meeting briefs |

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# offline checks, no building files or API credentials required:
python -m pytest -q -m 'not chair_data'
# put the data into 06_Data/ (see 06_Data/README.md), then:
python -m pytest 07_Code/tests -v
python 07_Code/plots/plot_split_timeline.py
python 07_Code/experiments/run_lightgbm.py
```

The WP1 development run is described step by step in [`07_Code/experiments/results/dev_v2/README.md`](07_Code/experiments/results/dev_v2/README.md).
