# WP2 and WP3: development results

These are exploratory results on 31 development events, not held-out estimates. Each LLM condition was run three times per event in two views. The full view retains actuator positions; the other view removes them. The two views and repeated runs are not independent events. The reference graph is provisional.

## WP2: what does building knowledge add?

The explanations use the same SHAP evidence within each event and view. The three conditions differ in the building information available. The main development comparison interleaved the conditions to reduce time-of-service effects.

| Condition | First cause correct, full | Without positions | Mechanism F1, full | Without positions |
|---|---:|---:|---:|---:|
| SHAP only | 79.57% | 80.65% | 0.6429 | 0.7718 |
| SHAP + short building description | 82.80% | 79.57% | 0.6965 | 0.6729 |
| SHAP + full control knowledge | 87.10% | 89.25% | 0.7953 | 0.7984 |

The short description did not consistently improve first-cause accuracy. Full control knowledge had the highest point estimate in both views. Mechanism scores use the 18 events with references. See the [full view](../07_Code/wp2/metrics_dev/mixed_full/summary.csv), [without positions](../07_Code/wp2/metrics_dev/mixed_no_positions/summary.csv) and [differences between rounds](../07_Code/wp2/metrics_dev/rounds.csv). The earlier round is retained for comparison, not pooled.

## WP3: fixed or adaptive queries?

T0 issues a fixed sequence of queries. T1 chooses the next query or stops. Both have the same query and time limits; T1 also spends tokens planning.

| View | Policy | First cause correct | Median queries | Median estimated tokens | Median seconds |
|---|---|---:|---:|---:|---:|
| Full | T0 | 93.55% | 6 | 7,395 | 21.24 |
| Full | T1 | 83.87% | 4 | 24,827 | 55.13 |
| Without positions | T0 | 87.10% | 6 | 6,970 | 20.15 |
| Without positions | T1 | 76.34% | 4 | 24,470 | 51.63 |

T1 made fewer queries, but had lower first-cause accuracy and longer median runtime in both views. The rules baseline was designed with development cases in view. See [full](../07_Code/wp3/t0_t1/dev_v2_full/summary.csv) and [without positions](../07_Code/wp3/t0_t1/dev_v2_no_positions/summary.csv). Timing is environment dependent.

## What can be reproduced?

The selected comparisons contain 558 WP2 and 372 WP3 LLM runs. Rules are separate. The CSVs contain scores, not raw traces. Use the per-run and paired tables for analysis. To recompute the round comparison from the repository root without overwriting the release:

```bash
work=$(mktemp -d)
cp -R 07_Code/wp2/metrics_dev "$work/"
python 07_Code/experiments/wp2_rounds.py --dir "$work/metrics_dev"
```

Rebuilding event evidence or re-scoring raw answers requires the original inputs and archives, which are not distributed. Control knowledge comes from the [BOPTEST test cases](https://github.com/ibpsa/project1-boptest) at e258948; see [the extraction script](../07_Code/experiments/control_knowledge.py). The proposed blind-test schedule and local review materials are not included.

The development endpoint was a third-party relay. Model identity could not be verified independently. Local budgets use a character-based token estimate, not billable usage. In a [separate 100-call diagnostic](../07_Code/experiments/relay_diagnostic_20261229/README.md), seven short prompts had unexpectedly large reported inputs. The cause is unresolved.

The current client records request ID, reported cache usage, and model and reasoning-effort comparisons per HTTP attempt. Missing fields are not treated as confirmations. These additions do not backfill historical runs. Responses defaults to medium effort; set LLM_REASONING_EFFORT=off for unsupported endpoints. Live calls require the intended provider's LLM_BASE_URL (including /v1), LLM_API_KEY and LLM_MODEL. Use LLM_WIRE_API=responses for the agent. Never commit credentials or raw logs.
