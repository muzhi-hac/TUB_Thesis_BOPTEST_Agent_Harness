"""切分函数的测试。运行：python3 -m pytest 07_Code/tests -v"""

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]  # 仓库根目录（Mac、Windows 都适用）
sys.path.insert(0, str(REPO / "07_Code" / "src"))
from splits import make_split_labels  # noqa: E402

pytestmark = pytest.mark.chair_data
DATA = REPO / "06_Data"
BUILDINGS = {
    "residential": DATA
    / "residential_bestest_hydronic_heat_pump"
    / "timeseries.csv",
    "office": DATA
    / "office_multizone_office_simple_air"
    / "timeseries.csv",
}


def load(name):
    """读取一栋楼的 sim_time_s，返回 (时间, 标签)。"""
    t = pd.read_csv(BUILDINGS[name], usecols=["sim_time_s"])["sim_time_s"]
    return t, make_split_labels(t)


@pytest.fixture(scope="module")
def res():
    return load("residential")


# ---------- 1. 精确小时数（示例，已写好）----------
def test_exact_hours(res):
    _, labels = res
    counts = labels.value_counts()
    assert counts["train"] == 3744
    assert counts["val"] == 1872
    assert counts["test"] == 2184
    assert counts["buffer"] == 960
    assert counts["unused"] == 8760


# ---------- 2. 只出现允许的标签 ----------
def test_only_known_labels(res):
    _, labels = res
    assert set(labels.unique()) == {"train", "val", "test", "buffer", "unused"}


# ---------- 3. 第一年全部是 unused ----------
def test_year1_unused(res):
    _, labels = res
    # 🖐️ TODO：前 8760 行必须全部是 "unused"
    assert (labels.iloc[:8760] == "unused").all()


# ---------- 4. 测试集里 7 个星期几各 312 小时 ----------
def test_test_weekdays(res):
    t, labels = res
    weekday = (t - 3600) // 86400 % 7
    # 🖐️ TODO：只取 labels == "test" 的行的 weekday，数每个值出现几次
    test_weekdays = weekday[labels == "test"]
    counts = test_weekdays.value_counts()
    assert len(counts) == 7
    assert (counts == 312).all()


# ---------- 5. val/test 和 train 之间至少隔 24 小时 ----------
def test_buffer_gap(res):
    _, labels = res
    is_train = labels == "train"
    is_eval = labels.isin(["val", "test"])
    for lag in range(1, 25):  # 往前、往后各看 1..24 小时
        # 🖐️ TODO：如果某个 eval 小时往前 lag 小时、或往后 lag 小时是 train，就违规
        #   提示：is_train.shift(lag, fill_value=False) 表示"lag 小时之前是不是 train"
        #         is_train.shift(-lag, fill_value=False) 表示"lag 小时之后是不是 train"
        too_close = is_eval & (is_train.shift(lag, fill_value=False) | is_train.shift(-lag, fill_value=False))
        assert not too_close.any(), f"eval 小时和 train 只隔了 {lag} 小时"


# ---------- 6. 每个月都有 val 和 test（季节分层）----------
def test_every_month_has_val_and_test(res):
    t, labels = res
    y2_day = (t - 3600) // 86400 - 365
    month = (
        pd.Timestamp("2025-01-01")
        + pd.to_timedelta(y2_day.clip(lower=0), unit="D")
    ).dt.month
    year2 = y2_day >= 0
    for m in range(1, 13):
        in_month = year2 & (month == m)
        # 🖐️ TODO：这个月里至少有一个 "val" 小时，也至少有一个 "test" 小时
        assert (labels[in_month] == "val").any(), f"month {m} 缺少 val 标签"
        assert (labels[in_month] == "test").any(), f"month {m} 缺少 test 标签"


# ---------- 7. 两栋楼的标签完全一致 ----------
def test_same_for_both_buildings():
    _, a = load("residential")
    _, b = load("office")
    assert (a.values == b.values).all()
