import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import run_wp1_full as w


def test_baseline_no_foreign_training_lags():
    y = np.arange(500, dtype=float)
    train = np.arange(170, 400)
    before = w.SeasonalNaive().fit(y, train).offsets.copy()
    y[:170] = 10000
    np.testing.assert_array_equal(before, w.SeasonalNaive().fit(y, train).offsets)
    with pytest.raises(ValueError):
        w.SeasonalNaive().fit(y, train[:100])


def test_calibration_never_uses_own_block():
    block = np.repeat([0, 1, 2], 24)
    y = np.ones(72)
    raw = np.tile([0., 1., 2.], (72, 1))
    before, _ = w.calibration.grouped(y, raw, .5, block)
    y[:24] = 500
    after, params = w.calibration.grouped(y, raw, .5, block)
    np.testing.assert_array_equal(before[:24], after[:24])
    assert after[24, 2] == 500 and params["active"]["n_val"] == 72


def test_confirmed_time_not_backdated():
    stats = w.detection_scores([0]*4+[5]*3, np.zeros(7), [(0,7)], 1, 2,3,0)
    assert stats['median_delay_h'] == 7 and stats['recall_6h'] == 0
    assert stats['recall_24h'] == 1
    stats = w.detection_scores([0]*4+[5]*3, np.zeros(7), [(0,6)], 1, 2,3,0)
    assert stats['recovery_only'] == 1 and stats['recall_24h'] == 0


def test_no_infeasible_fallback():
    z = np.full(24, 10.)
    with pytest.raises(ValueError):
        w.tune_kdg(z, np.zeros(24), [(0,12)], 1, z)


def test_interval_score_penalty():
    m = w.evaluate([0, 4], [1, 1], [2, 2], [3, 3], .5)
    assert m['RMSE'] == 2 and m['interval_score_80'] == 12


def test_distinct_budgets():
    for name, cls in w.MODELS.items():
        configs = w.configs_for(name)
        resolved = {tuple(getattr(cls(**cfg), k) for k in w.SEARCH[name]) for cfg in configs}
        assert len(resolved) == w.N_CONFIGS
