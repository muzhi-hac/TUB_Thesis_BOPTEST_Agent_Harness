"""Tests for models.py, detection.py and forecast_error.py on small synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detection import detect_events, match_events, zscore  # noqa: E402
from forecast_error import perturb_future, temperature_error  # noqa: E402
from models import MODELS, SeasonalNaive  # noqa: E402


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"T_out": rng.normal(5, 5, n), "hour": np.arange(n) % 24})
    y = np.clip(10 - X["T_out"].to_numpy() + rng.normal(0, 1, n), 0, None)
    return X, y


@pytest.mark.parametrize("name", ["linear_qr", "lightgbm", "mlp", "lstm"])
def test_models_output_three_sorted_nonnegative_quantiles(name):
    X, y = synthetic()
    model = MODELS[name]()
    if name == "lstm":
        model.max_epochs = 5
        rows = X.index[30:]
        model.fit(X.loc[rows], y[30:], X_context=X)
        P = model.predict(X.loc[rows[:50]], X_context=X)
    else:
        if name == "mlp":
            model.max_epochs = 20
        model.fit(X, y)
        P = model.predict(X.iloc[:50])
    assert P.shape == (50, 3)
    assert (np.diff(P, axis=1) >= 0).all() and (P >= 0).all()


def test_lstm_requires_history():
    X, y = synthetic(100)
    m = MODELS["lstm"]()
    m.max_epochs = 1
    with pytest.raises(ValueError):
        m.fit(X.iloc[:50], y[:50], X_context=X)          # rows 0..22 have no 24 h history


def test_seasonal_naive_uses_last_week():
    y = np.arange(400, dtype=float)
    P = SeasonalNaive().fit(y, np.arange(50, 300)).predict_rows([350])
    assert np.isclose(P[0, 1], 350.0)                     # y[182] + median residual 168


def test_zscore_floor():
    z = zscore([1.0], [0.0], [0.0], [0.001], w_min=0.5)
    assert np.isclose(z[0], 2.0)


def test_detect_events_min_duration_and_merge():
    z = np.array([0, 5, 5, 5, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 5, 5, 0], float)
    assert detect_events(z, k=3, d=3, g=1) == [(1, 4), (5, 8)]     # gap of 1 h is not < 1
    assert detect_events(z, k=3, d=3, g=2) == [(1, 8)]             # gap of 1 h < 2 -> merged
    assert detect_events(z, k=3, d=2, g=1) == [(1, 4), (5, 8), (15, 17)]


def test_detect_events_does_not_cross_blocks():
    z = np.array([5, 5, 5, 5], float)
    assert detect_events(z, 3, 3, 0, block_id=[0, 0, 1, 1]) == []


def test_match_events():
    m = match_events([(10, 20), (200, 210)], [(12, 84)], tolerance_after=24)
    assert m["recall"] == 1.0 and m["false_alarms"] == 1 and np.isclose(m["precision"], 0.5)


def test_boptest_temperature_error_grows_with_lead_time():
    rng = np.random.default_rng(0)
    p = {"F0": 0, "K0": 0.6, "F": 0.92, "K": 0.4, "mu": 0}
    paths = np.array([temperature_error(24, rng, **p) for _ in range(3000)])
    assert abs(paths[:, 0].std() - 0.6) < 0.05                   # initial std = K0
    assert paths[:, 23].std() > paths[:, 0].std()


def test_solar_forecast_zero_at_night_and_nonnegative():
    w = pd.DataFrame({"outdoor_temperature_c": np.zeros(24),
                      "global_horizontal_solar_w_m2": np.r_[np.zeros(6), np.full(12, 300.0), np.zeros(6)]})
    fc = perturb_future(w, np.random.default_rng(1), "high")
    s = fc["global_horizontal_solar_w_m2"].to_numpy()
    assert (s >= 0).all() and (s[:6] == 0).all() and (s[-6:] == 0).all()
    assert perturb_future(w, np.random.default_rng(1), None).equals(w)


def test_synthetic_faults_only_change_planned_windows():
    import synthetic_faults as sf
    y2_day = np.repeat(np.arange(365), 24)
    hour = np.tile(np.arange(24), 365)
    y = np.full(len(y2_day), 2.0)
    yf = sf.inject(y, hour, "residential", "heating_kw", y2_day, scale_ref=5.0, capacity=10.0)
    changed = yf != y
    w = sf.fault_windows("residential", "heating_kw", y2_day)
    planned = np.zeros(len(y), bool)
    for split in ("val", "test"):
        for _, m in w[split]:
            planned |= m
    assert changed.any() and not (changed & ~planned).any()
    assert len(w["val"]) == 4 and len(w["test"]) == 4
    assert sf.inject(y, hour, "office", "hvac_electric_kw", y2_day, 5.0, 10.0).tolist() == y.tolist()


@pytest.mark.parametrize('name', list(MODELS))
def test_wp1_snapshot_matches_in_memory(name, tmp_path):
    from wp1_bundle import save_bundle, load_bundle
    X, y = synthetic(120)
    cfg = {"max_epochs": 2} if name in ("mlp", "lstm") else {}
    model = MODELS[name](seed=2, **cfg)
    kw = {"X_context": X} if name == 'lstm' else {}
    model.fit(X.iloc[24:], y[24:], **kw)
    path = tmp_path/'model'
    save_bundle(path, model, X.columns, cfg, {}, {}, (2., 3, 6), .5)
    restored, meta = load_bundle(path, X.columns)
    assert meta['kdg'] == [2., 3, 6]
    np.testing.assert_allclose(model.predict(X.iloc[24:], **kw), restored.predict(X.iloc[24:], **kw))
    with pytest.raises(ValueError):
        load_bundle(path, X.columns[::-1])
