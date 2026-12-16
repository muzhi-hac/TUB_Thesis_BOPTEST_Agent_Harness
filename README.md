# Building energy forecasting, anomaly detection and LLM explanations on BOPTEST

Master's thesis (M.Sc. Informatik, TU Berlin), Zeyu Wang.
Research proposal: [`docs/proposal/Research_Proposal_Zeyu_Wang_v4.pdf`](docs/proposal/Research_Proposal_Zeyu_Wang_v4.pdf)

| Work package | Comparison |
|---|---|
| WP1 | One base model per building and load (linear QR, LightGBM, MLP, LSTM) used for both 24 h forecasting and event-level anomaly detection; accuracy, interval quality and computational cost |
| WP2 | LLM explanations with SHAP-only evidence vs. SHAP + non-numerical building knowledge |
| WP3 | Vanilla tool-calling LLM agent vs. targeted harness mechanisms against its most frequent failure modes |

## Status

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

**To decide on 14 December**
- [ ] Load vs. building weighting; whether alarm timeliness becomes a criterion
- [ ] Count only in-fault confirmations; report recovery-only alarms separately
- [ ] 32 paired interventions (8 types × 4 dates), half locked as a blind set

**Open**
- [ ] Blind physical test set and final model lock
- [ ] Alarm scoring and cost scripts for the paired runs (outputs included, scripts follow)
- [ ] Data audit, third building (if needed)

### Later phases

- [ ] WP2: evidence bundles; SHAP-only vs. knowledge-enriched explanations (pipeline prototyped, not in this repository yet)
- [ ] WP3: tool package, vanilla agent, failure analysis, harness design (prototyped, not in this repository yet)
- [ ] Held-out comparison of all agent configurations
- [ ] Thesis writing

![Split timeline](docs/figures/split_timeline.png)

## Repository layout

| Path | Content |
|---|---|
| `06_Data/` | BOPTEST data from the chair (**not included**, see `06_Data/README.md`) |
| `07_Code/src/` | Pipeline code: `splits.py`, `features.py`, `forecast_error.py`, `models.py`, `metrics.py`, `calibration.py`, `detection.py`, `synthetic_faults.py`, `wp1_bundle.py`, `context_builder.py` |
| `07_Code/contexts/` | Generated LLM context files per building |
| `07_Code/experiments/` | Experiment scripts and results |
| `07_Code/boptest/` | BOPTEST reproduction check and paired fault runs |
| `07_Code/tests/` | pytest tests (53) |
| `07_Code/data_audit/` | Audit scripts |
| `07_Code/baseline/` | First LightGBM quantile baseline |
| `07_Code/plots/` | Figure scripts |
| `docs/` | Audit reports, split design, figures, proposal, meeting briefs |

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the data into 06_Data/ (see 06_Data/README.md), then:
python -m pytest 07_Code/tests -v
python 07_Code/plots/plot_split_timeline.py
python 07_Code/experiments/run_lightgbm.py
```

The WP1 development run is described step by step in [`07_Code/experiments/results/dev_v2/README.md`](07_Code/experiments/results/dev_v2/README.md).
