import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detection import match_events


def test_misses_count_as_zero():
    for alarms in ([], [(50, 51)]):
        assert match_events(alarms, [(0, 10)])["f1"] == 0


def test_empty_truth():
    for alarms in ([], [(0, 1)]):
        result = match_events(alarms, [])
        assert math.isnan(result["f1"])
        assert result["false_alarms"] == len(alarms)


def test_duplicates():
    result = match_events([(0, 2), (4, 6)], [(0, 8)])
    assert result["duplicate_alarms"] == result["false_alarms"] == 1
    assert result["f1"] == 2 / 3


def test_one_long_alarm():
    assert match_events([(0, 20)], [(0, 2), (10, 12)])["recall"] == 0.5


def test_recovery():
    result = match_events([(33, 34)], [(0, 10)])
    assert result["recovery_only"] == 1 and result["recall_during_fault"] == 0
    assert match_events([(34, 35)], [(0, 10)])["recall"] == 0


def test_compressed_calendar():
    assert match_events([(2, 3)], [(0, 2)], block_id=[1, 1, 2])["recall"] == 0
