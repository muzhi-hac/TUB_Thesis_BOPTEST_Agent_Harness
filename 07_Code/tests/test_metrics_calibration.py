"""Unit tests for metrics.py and calibration.py on small synthetic data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import calibration  # noqa: E402
from metrics import coverage, evaluate, pinball  # noqa: E402


def test_pinball_penalises_underprediction_more_for_p90():
    y = np.array([10.0])
    under = pinball(y, np.array([8.0]), 0.9)   # predicted too low
    over = pinball(y, np.array([12.0]), 0.9)   # predicted too high
    assert np.isclose(under, 0.9 * 2) and np.isclose(over, 0.1 * 2)


def test_coverage_is_inclusive():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert coverage(y, np.full(4, 2.0), np.full(4, 3.0)) == 0.5


def test_evaluate_splits_active_and_inactive():
    y = np.array([0.0, 0.0, 5.0, 5.0])
    m = evaluate(y, np.zeros(4), np.array([0, 0, 5, 5.0]), np.array([0, 0, 4, 6.0]), active_threshold=0.5)
    assert m["active_share"] == 0.5
    assert m["cov_inactive"] == 1.0 and m["cov_active"] == 0.5
    assert m["miss_above_active"] == 0.5


def test_sym_cqr_reaches_nominal_coverage_on_calibration_data():
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    lo, hi = np.full_like(y, -0.5), np.full_like(y, 0.5)          # far too narrow
    prm = calibration.fit(y, lo, hi, "sym", coverage=0.8)
    p10, _, p90 = calibration.apply(prm, lo, np.zeros_like(y), hi)
    # apply() clips at 0 for loads; check the upper side and the score quantile instead
    assert prm["q"] > 0
    assert abs(np.mean(np.abs(y) <= 0.5 + prm["q"]) - 0.8) < 0.02


def test_asym_widens_only_the_side_that_misses():
    y = np.array([5.0] * 90 + [12.0] * 10)                         # misses only above
    lo, hi = np.full(100, 4.0), np.full(100, 6.0)
    prm = calibration.fit(y, lo, hi, "asym", coverage=0.8)
    assert prm["q_hi"] > 0 and prm["q_lo"] <= 0


def test_grouped_cqr_uses_prediction_not_truth():
    p50 = np.array([0.0] * 50 + [5.0] * 50)
    y = np.concatenate([np.zeros(50), np.full(50, 9.0)])
    lo, hi = np.maximum(p50 - 1, 0), p50 + 1
    prm = calibration.fit(y, lo, hi, "asym_grp", p50_val=p50, threshold=0.5)
    assert prm["active"]["n_val"] == 50 and prm["inactive"]["n_val"] == 50
    assert prm["active"]["q_hi"] > 0 and prm["inactive"]["q_hi"] <= 0


def test_apply_keeps_interval_valid():
    prm = {"method": "asym", "q_lo": -3.0, "q_hi": -3.0}           # shrinking correction
    p10, p50, p90 = calibration.apply(prm, np.array([1.0]), np.array([2.0]), np.array([3.0]))
    assert p10[0] <= p50[0] <= p90[0] and p10[0] >= 0
