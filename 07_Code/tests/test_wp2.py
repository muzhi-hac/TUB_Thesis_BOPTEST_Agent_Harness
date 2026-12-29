"""Tests for the WP2 building blocks: time labels, bundles, prompts, fidelity."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fidelity  # noqa: E402
from evidence import build_bundle, time_label  # noqa: E402
from prompts import SYSTEM, TASK, build_messages  # noqa: E402


def test_time_label_uses_start_of_hour_and_boptest_weekday():
    assert time_label(3600) == "Jan 01 00:00, Mon"                 # first row = 00:00-01:00, day 0 = Monday
    assert time_label(365 * 86400 + 3600) == "Jan 01 00:00, Tue"   # year 2 starts on a Tuesday


def _bundle(note=None):
    n = 24
    df = pd.DataFrame({"sim_time_s": 3600 * np.arange(1, 24 * 10 + 1), "outdoor_temperature_c": 5.0,
                       "sig": np.r_[np.zeros(24 * 9), np.ones(24)]})
    rows = np.arange(24 * 9, 24 * 10)
    y = np.full(n, 4.0)
    P = np.column_stack([np.full(n, 1.0), np.full(n, 2.0), np.full(n, 3.0)])
    return build_bundle(building_alias="building_x", load="heating_kw", df=df, rows=rows, y=y, P=P,
                        z=(y - 2) / 2, events=[(0, 24)], shap_top=[] if note is None else [{"note": note}],
                        signal_cols=["sig"], units={"sig": "K"}, detection_params={"k": 2.0})


def test_bundle_content_and_signal_change():
    b = _bundle()
    assert b["summary"]["observed_energy_kwh"] == 96.0
    assert b["summary"]["hours_outside_p10_p90"] == 24
    assert b["hvac_signals"][0]["signal"] == "sig" and b["hvac_signals"][0]["window_mean"] == 1.0
    assert len(b["bundle_hash"]) == 16


def test_bundle_rejects_fault_wording():
    with pytest.raises(ValueError):
        _bundle(note="injected fault")


def test_conditions_differ_only_by_knowledge_block():
    b = _bundle()
    a = build_messages(b, {"time": {}, "columns": {}})
    k = build_messages(b, {"time": {}, "columns": {}}, {"hvac": "heat pump"})
    assert a[0] == k[0] and a[0]["content"] == SYSTEM
    assert "## Building knowledge" not in a[1]["content"] and "## Building knowledge" in k[1]["content"]
    assert a[1]["content"].endswith(TASK) and k[1]["content"].endswith(TASK)
    assert k[1]["content"].replace("## Building knowledge\n" + '{"hvac": "heat pump"}' + "\n\n", "") == a[1]["content"]


def test_fidelity_flags_invented_numbers_and_times():
    b = _bundle()
    good = "Observed energy was 96.0 kWh versus an expected 48.0 kWh, starting Jan 10 00:00."
    bad = "The heat pump drew 7.3 kW at Jan 12 05:00."
    assert fidelity.check(good, b)["fidelity"] == 1.0
    r = fidelity.check(bad, b)
    assert r["n_supported"] == 0 and len(r["unsupported"]) == 2


def test_fidelity_accepts_kelvin_celsius_conversion_and_skips_numbering():
    b = {"t": 294.15}
    r = fidelity.check("1. Observations: zone at 21.0 °C over 4 sections", b)
    assert r["n_claims"] == 1 and r["fidelity"] == 1.0


def test_dictionary_time_convention_matches_bundle_labels():
    from prompts import relevant_dictionary
    dd = relevant_dictionary({"time": {"description": "END of step"}, "columns": {}}, _bundle())
    assert "START" in dd["time"]["description"] and "END" not in dd["time"]["description"]


def test_fidelity_handles_unicode_minus_and_thousands_separator():
    b = {"t": -2.1, "p": 2253.387}
    r = fidelity.check("Outdoor mean −2.1°C, power 2,253.387 W", b)
    assert r["fidelity"] == 1.0, r
