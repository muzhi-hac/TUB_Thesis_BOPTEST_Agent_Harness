"""Tests for the WP3 tool package and the extended building knowledge."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
from agent_tools import TOOL_SPECS, parse_time  # noqa: E402
from context_builder import check_leaks  # noqa: E402
from evidence import time_label  # noqa: E402


def test_parse_time_is_inverse_of_time_label():
    for row in (8760, 8760 + 24 * 111 + 6, 17519):
        label = time_label((row + 1) * 3600)          # row r is stamped at (r + 1) * 3600 s
        assert parse_time(label.split(",")[0]) == row


def test_parse_time_rejects_invalid():
    with pytest.raises(ValueError):
        parse_time("Feb 30 00:00")
    with pytest.raises(ValueError):
        parse_time("Apr 22 24:00")


def test_tool_specs_match_toolbox_methods():
    from agent_tools import ToolBox
    for spec in TOOL_SPECS:
        assert callable(getattr(ToolBox, spec["name"]))
        assert spec["parameters"]["additionalProperties"] is False
    # tool descriptions may say "anomalies" (that is the task) but nothing about injection or overriding
    import re
    text = json.dumps(TOOL_SPECS).lower()
    assert not re.search(r"\binject|\boverrid|\boverwrit|_activate|\bfault", text)


@pytest.mark.parametrize("alias", ["building_1", "building_2"])
def test_extended_knowledge_extends_base_without_leaks(alias):
    ctx = REPO / "07_Code" / "contexts" / alias
    base = json.loads((ctx / "building_knowledge.json").read_text())
    ext = json.loads((ctx / "building_knowledge_extended.json").read_text())
    for k, v in base.items():
        assert ext[k] == v                             # base facts unchanged
    assert "occupancy_schedule" in ext and "baseline_control_detail" in ext
    check_leaks(ext)


@pytest.mark.chair_data
def test_residential_controller_schedule_runs_one_day_early():
    """Documented rule: controller setpoint = comfort bound + 0.2 K (occupied) / + 5.5 K (unoccupied).
    Data finding (11.12.2026): the controller's own weekly schedule treats Fri + Sat as weekend while the
    occupancy / comfort schedule treats Sat + Sun as weekend, and it leaves 'occupied' at 06:00 instead of 07:00.
    The offsets are therefore 0.2 / 5.5 where both agree and -0.5 / 6.2 where they disagree."""
    import pandas as pd
    d = pd.read_csv(REPO / "06_Data" / "residential_bestest_hydronic_heat_pump" / "timeseries.csv",
                    usecols=["sim_time_s", "LowerSetp[1]", "oveTSet_u"]).iloc[8760:]
    t0 = d["sim_time_s"] - 3600
    hour, wd = t0 // 3600 % 24, t0 // 86400 % 7
    off = (d["oveTSet_u"] - d["LowerSetp[1]"]).round(2)
    assert set(off.unique()) <= {0.2, 5.5, -0.5, 6.2}
    noon = off[hour == 12]
    assert (noon[wd[hour == 12] == 4] == 6.2).all()      # Friday noon: controller occupied, nobody home
    assert (noon[wd[hour == 12] == 6] == -0.5).all()     # Sunday noon: occupied, controller unoccupied
