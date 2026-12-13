"""Tests for the context split (data dictionary vs. building knowledge)."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
from context_builder import build_contexts, check_leaks  # noqa: E402
from features import build_features  # noqa: E402

DATA = REPO / "06_Data"
FOLDERS = ["office_multizone_office_simple_air", "residential_bestest_hydronic_heat_pump"]


def load(folder):
    k = json.loads((DATA / folder / "knowledge.json").read_text())
    header = (DATA / folder / "timeseries.csv").open().readline().strip().split(",")
    return k, header


@pytest.mark.chair_data
@pytest.mark.parametrize("folder", FOLDERS)
def test_no_leaks_and_no_excluded_sections(folder):
    k, header = load(folder)
    dd, bk = build_contexts(k, header)          # raises on leaks
    for ctx in (dd, bk):
        text = json.dumps(ctx)
        assert k["case_id"] not in text and k["run_id"] not in text
        assert "sources" not in ctx and "run" not in ctx


@pytest.mark.chair_data
@pytest.mark.parametrize("folder", FOLDERS)
def test_dictionary_covers_model_inputs_and_loads(folder):
    import pandas as pd
    k, header = load(folder)
    dd, _ = build_contexts(k, header)
    df = pd.read_csv(DATA / folder / "timeseries.csv", nrows=48)
    for col in build_features(df).columns:
        assert col in dd["columns"], col
    for load_name, spec in k["time_series"]["loads"].items():
        assert (load_name in dd["columns"]) == bool(spec)


@pytest.mark.chair_data
@pytest.mark.parametrize("folder", FOLDERS)
def test_knowledge_only_in_enriched_context(folder):
    k, header = load(folder)
    dd, bk = build_contexts(k, header)
    assert bk["hvac"] and bk["baseline_control"]
    assert "hvac" not in dd and "baseline_control" not in dd
    # control rule text must not appear in the dictionary
    rule = json.dumps(bk["baseline_control"])[:60]
    assert rule not in json.dumps(dd)


def test_check_leaks_catches_fault_wording():
    with pytest.raises(ValueError):
        check_leaks({"note": "Reheat valve stuck open (injected fault)"})
    with pytest.raises(ValueError):
        check_leaks({"x": "hvac_oveZonActCor_yReaHea_activate"})
