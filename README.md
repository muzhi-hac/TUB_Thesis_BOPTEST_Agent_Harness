# Building energy forecasting, anomaly detection and LLM explanations on BOPTEST

Master's thesis (M.Sc. Informatik, TU Berlin), Zeyu Wang.
Research proposal: [`docs/proposal/Research_Proposal_Zeyu_Wang_v4.pdf`](docs/proposal/Research_Proposal_Zeyu_Wang_v4.pdf)

| Work package | Comparison |
|---|---|
| WP1 | One base model per building and load (linear QR, LightGBM, MLP, LSTM) used for both 24 h forecasting and event-level anomaly detection; accuracy, interval quality and computational cost |
| WP2 | LLM explanations with SHAP-only evidence vs. SHAP + non-numerical building knowledge |
| WP3 | Vanilla tool-calling LLM agent vs. targeted harness mechanisms against its most frequent failure modes |

## Status

### Month 1 – data preparation (current)

**Done**
- [x] Data audit, office → [`docs/data_audit_office.md`](docs/data_audit_office.md)
- [x] Data audit, residential → [`docs/data_audit_residential.md`](docs/data_audit_residential.md)
- [x] Blocked train / validation / test split with 24 h buffers, 7 tests passing → [`docs/split_design.md`](docs/split_design.md), `07_Code/src/splits.py`
- [x] First LightGBM quantile baseline, office, old split → [`07_Code/baseline/results_2026-11-19.md`](07_Code/baseline/results_2026-11-19.md)
- [x] LightGBM baseline under the new split, both buildings, coverage reported for all / active / inactive hours → [`07_Code/experiments/results/lightgbm_2026-12-10_summary.md`](07_Code/experiments/results/lightgbm_2026-12-10_summary.md)
- [x] Interval calibration on validation (CQR; global vs. grouped by predicted activity), both buildings, all loads → same file
- [x] Context split: data dictionary vs. building knowledge, with leak check → [`docs/context_split.md`](docs/context_split.md), `07_Code/src/context_builder.py`
- [x] Fault injection plan via BOPTEST override points (draft for discussion) → [`docs/fault_injection_plan.md`](docs/fault_injection_plan.md)

**Open**
- [ ] Data audit, third building (waiting for data)
- [ ] Faulty simulation runs and labelled anomaly set (depends on the fault plan)

### Later phases

- [ ] Month 2 – WP1: linear QR, LightGBM, MLP, LSTM; forecasting, detection and cost tests
- [ ] Month 3 – WP2: evidence bundles; SHAP-only vs. knowledge-enriched explanations
- [ ] Month 4 – WP3: tool package, vanilla agent, failure analysis, harness design
- [ ] Month 5 – WP3: held-out comparison of all agent configurations
- [ ] Month 6 – code cleanup, documentation, thesis writing

![Split timeline](docs/figures/split_timeline.png)

## Repository layout

| Path | Content |
|---|---|
| `06_Data/` | BOPTEST data from the chair (**not included**, see `06_Data/README.md`) |
| `07_Code/src/` | Reusable pipeline code: `splits.py`, `features.py`, `metrics.py`, `calibration.py`, `context_builder.py` |
| `07_Code/contexts/` | Generated LLM context files per building |
| `07_Code/experiments/` | Experiment scripts and results |
| `07_Code/tests/` | pytest tests |
| `07_Code/data_audit/` | Audit scripts |
| `07_Code/baseline/` | First LightGBM quantile baseline |
| `07_Code/plots/` | Figure scripts |
| `docs/` | Audit reports, split design, figures, proposal |

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the data into 06_Data/ (see 06_Data/README.md), then:
python -m pytest 07_Code/tests -v
python 07_Code/plots/plot_split_timeline.py
python 07_Code/experiments/run_lightgbm.py
```
