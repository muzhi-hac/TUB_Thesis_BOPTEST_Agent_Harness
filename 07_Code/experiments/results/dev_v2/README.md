# Development run v2 · 2026-12-12

Only normal training and development windows were used for model fitting and scoring. The eight intervention dates are development examples, not a sample for confirmatory inference. A fit is not an independent intervention.

## Reproduction (WSL; run from repository root with private input data present)

1. Start the repository-matched BOPTEST service locally; verify version 1.0.0-dev. A clean run generates all eight pairs. To reuse a compatible previous R3 pilot, pass its directory with --reuse-r3 to dev_pairs.py.
2. Run the steps below, each in its own clean output tree. The pair runner will resume the same protocol, one simulated test at a time. Retuning can resume after a partial run; do not reuse the same work directory after changing the training code.

    python 07_Code/boptest/dev_pairs.py

    python 07_Code/experiments/retune_dev.py --root 06_Data/search_v2 --pilot 06_Data/paired_dev/R3

    python 07_Code/experiments/dev_sensitivity.py 06_Data/sensitivity.csv

    python 07_Code/experiments/paired_review.py --root 06_Data/search_v2 --pairs 06_Data/paired_dev --dest 06_Data/dev_review

    python 07_Code/experiments/benchmark_dev.py 06_Data/search_v2

    python -m pytest -q 07_Code/tests

3. `paired_review.py` (alarm scoring on the paired runs) and `benchmark_dev.py` (cost check) are not in this repository yet, because they also build inputs for the later work packages. Their outputs are included here: `events.csv`, `event_summary.csv`, `by_case.csv`, `cost_dev.csv`, `cost_summary.csv`. `dev_tables.py` regenerates the grouped tables from the CSVs in this folder.

## Interpretation

* dev.csv: training-only inner search, seeded refits, out-of-block normal validation calibration, tuned synthetic thresholds. Relative bundle paths are resolved under the WSL search root. This is not the physical-event result table.
* events.csv: 8 pairs × 4 families × 3 seeds × 2 rules × 2 arms. Common rule: k=2,d=3,g=6. Tuned rule: calibrated using synthetic events on the same dates. first_h counts from 1; a blank means no alarm in 96 h. The same physical difference is repeated in each arm; never sum it across runs.
* For a normal arm, active_alarm means an alarm in the first 72 h. A coincident alarm on a normal twin is not proof of a successful fault diagnosis. An alert in hours 73–96 alone is recovery_only. The eight separate normal windows do not estimate the annual false alarm rate.
* Forward check: fixed origin, default settings, single seed; four Mondays and sixteen other weekdays, all drawn only from training blocks. This check is not a test-week benchmark.
* Costs: warm-up then median of three 24-hour timing calls per load; training is one seed-0 refit, process high-water RSS includes imports. Natural explainers differ by family. Do not infer causation or explanations of the sorted/clipped median from the raw head.
