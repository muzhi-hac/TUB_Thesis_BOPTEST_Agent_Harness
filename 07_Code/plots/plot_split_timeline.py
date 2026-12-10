"""Split timeline figure for the supervisor meeting.

Panel 1: split label of every hour in year 2 (13 cycles).
Panel 2: residential daily heating energy, background shaded by split.
Panel 3: zoom into one cycle (28 days) with weekdays and buffers A/B/C.

Run from the repo root:  python 07_Code/plots/plot_split_timeline.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
from splits import make_split_labels  # noqa: E402

DATA = REPO / "06_Data" / "residential_bestest_hydronic_heat_pump" / "timeseries.csv"
OUT = REPO / "docs" / "figures" / "split_timeline.png"

# Categorical slots 1-3 of the reference palette, fixed order; buffer is a neutral gray.
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894", "buffer": "#c8c8c8"}
CODE = {"train": 0, "val": 1, "test": 2, "buffer": 3}
TEXT, TEXT2 = "#191919", "#666666"
WEEKDAY = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

d = pd.read_csv(DATA, usecols=["sim_time_s", "heating_kw"])
d["label"] = make_split_labels(d["sim_time_s"])
y2 = d[d["label"] != "unused"].copy()
y2["day"] = (y2["sim_time_s"] - 3600) // 86400 - 365          # 0..364
y2["hour_of_y2"] = np.arange(len(y2))

# One label per day (all hours of a day share a label by design).
daily = y2.groupby("day").agg(label=("label", "first"), heat_kwh=("heating_kw", "sum"))
assert (y2.groupby("day")["label"].nunique() == 1).all()

cmap = plt.matplotlib.colors.ListedColormap([COLORS[k] for k in CODE])
month_starts = pd.date_range("2025-01-01", periods=12, freq="MS")
month_days = (month_starts - pd.Timestamp("2025-01-01")).days

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig = plt.figure(figsize=(11, 6.2), constrained_layout=True)
gs = fig.add_gridspec(3, 1, height_ratios=[0.45, 2.2, 1.0])

# ---------- Panel 1: split strip over the whole year ----------
ax1 = fig.add_subplot(gs[0])
codes = daily["label"].map(CODE).to_numpy()[None, :]
ax1.imshow(codes, aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5,
           extent=[0, 365, 0, 1], interpolation="nearest")
for c in range(1, 14):
    ax1.axvline(c * 28, color="white", lw=1.2)
ax1.set_yticks([])
ax1.set_xlim(0, 365)
ax1.set_xticks(month_days, [m.strftime("%b") for m in month_starts])
ax1.set_title("Year 2: 13 cycles × 28 days", loc="left", color=TEXT, fontsize=10)
handles = [Patch(color=COLORS[k], label=f"{k}  ({(y2['label'] == k).sum()} h)")
           for k in ["train", "val", "test", "buffer"]]
ax1.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4,
           frameon=False, fontsize=9, borderaxespad=0.2)

# ---------- Panel 2: daily heating energy with split shading ----------
ax2 = fig.add_subplot(gs[1], sharex=ax1)
for day, lab in daily["label"].items():
    ax2.axvspan(day, day + 1, color=COLORS[lab], alpha=0.22, lw=0)
ax2.plot(daily.index + 0.5, daily["heat_kwh"], color=TEXT, lw=1.2)
ax2.set_ylabel("Residential heating\n[kWh per day]")
ax2.set_ylim(bottom=0)
ax2.grid(axis="y", color="#e6e6e6", lw=0.8)
ax2.spines[["top", "right"]].set_visible(False)
ax2.tick_params(labelbottom=True)
ax2.text(195, 85, "every month contains train, val and test days\n(summer weeks: heating ≈ 0, i.e. inactive hours)",
         ha="center", va="center", color=TEXT2)

# ---------- Panel 3: zoom into cycle 1 ----------
ax3 = fig.add_subplot(gs[2])
c1 = daily.loc[0:27]
for day, lab in c1["label"].items():
    ax3.add_patch(plt.Rectangle((day + 0.04, 0), 0.92, 1, color=COLORS[lab], lw=0))
    wd = WEEKDAY[(day + 365) % 7]
    ax3.text(day + 0.5, 0.5, wd, ha="center", va="center", fontsize=7.5,
             color="white" if lab != "buffer" else TEXT, rotation=90)
for day, name in [(0, "C"), (13, "A"), (20, "B")]:
    ax3.text(day + 0.5, 1.12, name, ha="center", va="bottom", fontsize=10,
             fontweight="bold", color=TEXT)
ax3.set_xlim(0, 28)
ax3.set_ylim(0, 1.45)
ax3.set_yticks([])
ax3.set_xticks(np.arange(28) + 0.5, [str(i) for i in range(28)], fontsize=7)
ax3.set_xlabel("day within cycle (cycle 1 shown; every cycle is identical and starts on a Tuesday)")
ax3.spines[["top", "right", "left"]].set_visible(False)
ax3.set_title("One cycle: buffers C (test→train), A (train→val), B (val→test); "
              "test weeks stay complete Tue–Mon", loc="left", color=TEXT, fontsize=10)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=160, facecolor="white")
print("saved", OUT)
