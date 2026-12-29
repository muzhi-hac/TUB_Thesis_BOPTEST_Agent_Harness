"""Tests for the WP3 harness checks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import harness  # noqa: E402

GOOD = """**Verdict:** deviation explained by normal operation or model error

**Observations:**
- Heating was 3 kW above P50 at 06:00 [predict_load]
- No event detected [detect_anomalies]

**Alternative explanations:** the model underestimates Fridays.

**Uncertainty:** no valve position data.

**Recommended checks:**
- none needed"""


def test_h2_accepts_well_formed_answer_with_markdown():
    assert harness.check_h2(GOOD, []) is None
    assert harness.parse_verdict(GOOD) == "deviation explained by normal operation or model error"


def test_h2_rejects_missing_sections_invalid_verdict_and_untagged_bullets():
    assert "missing" in harness.check_h2("The valve is stuck.", [])
    bad = GOOD.replace("deviation explained by normal operation or model error", "probably fine")
    assert "verdict must be" in harness.check_h2(bad, [])
    untagged = GOOD.replace(" [predict_load]", "")
    assert "do not end with their source tool" in harness.check_h2(untagged, [])


def test_h1_requires_track_record_before_equipment_claims():
    assert harness.check_h1("The reheat valve is stuck open.", []) is not None
    assert harness.check_h1("The reheat valve is stuck open.",
                            [{"type": "tool", "name": "get_model_track_record"}]) is None
    assert harness.check_h1("Nothing unusual; consumption follows the schedule.", []) is None


def test_configs_offer_track_record_only_with_h1():
    names = lambda c: {s["name"] for s in harness.CONFIGS[c]["tools"]}
    assert "get_model_track_record" not in names("vanilla") | names("H2")
    assert "get_model_track_record" in names("H1") & names("All")
