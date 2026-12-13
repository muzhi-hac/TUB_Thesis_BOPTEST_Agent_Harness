# Local BOPTEST reproduces the chair's data (11.12.2026)

Local BOPTEST `1.0.0-dev` (github ibpsa/project1-boptest, commit e258948, 2026-11-25), Docker Desktop on Windows/WSL2,
settings from `knowledge.json["run"]`: step 3600 s, embedded baseline controller (no inputs), constant price,
no forecast uncertainty. Script: `reproduce_check.py`; per-column results: `results/reproduce_*.csv`.

| Building | Check | heating_kw mean abs diff | electricity mean abs diff | corr (heating) |
|---|---|---|---|---|
| residential | A: start 0, first 4 weeks | 0.0000 kW | 0.0000 kW | 1.0000 |
| residential | B: Jan 15 of year 2, 7-day warm-up, 1 week | 0.052 kW (1.3 %) | 0.009 kW | 0.9999 |
| office | A: start 0, first 4 weeks | 0.0000 kW | 0.0000 kW | 1.0000 |
| office | B: Jan 15 of year 2, 7-day warm-up, 1 week | 0.0005 kW | 0.0003 kW | 1.0000 |

- Check A: the data are reproduced exactly -> same model, settings and sampling (values returned by `/advance`).
- Check B: a 7-day warm-up from a mid-year start reproduces the continuous run within ~1 % (residential) and
  ~0.01 % (office). Exception: idle chilled-water loop temperatures in January differ by ~5 K (loop not in use);
  to be re-checked in summer.
- Consequence: fault windows can be simulated as (7-day warm-up + window) with and without the override; the
  fault-free twin from the same start is the counterfactual.
- The residential controller-schedule shift (data_audit_residential.md, finding 9) is therefore a property of the
  BOPTEST test case, not of the chair's run setup.
- Speed: residential ~15 simulated hours/s; office ~0.7 simulated hours/s (one 7-day warm-up + 7-day window ~7–8 min).
