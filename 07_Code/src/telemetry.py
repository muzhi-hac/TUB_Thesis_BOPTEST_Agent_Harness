"""Shared WP3 query tools on ONE frozen event (used by T0, T1 and the rule reference).

The event package holds only hours up to alarm confirmation, so no tool can return later
data. Every returned number is an evidence item with an id and the exact (point, statistic,
window) it was computed from; `recompute` repeats that computation from the package.
"""
import json
import math
import re
from pathlib import Path

import pandas as pd

from context_builder import check_leaks
from evidence import time_label

VIEWS = ("summary", "hourly")
MAX_POINTS_PER_CALL, SUMMARY_HOURS, HOURLY_HOURS = 6, (3, 24), 12
# Applied actuator positions. In BOPTEST they show the overwritten value directly; a real control
# system often shows only the command, so view "no_positions" hides them (setpoints stay visible).
POSITIONS = re.compile(r"(_y(ReaHea|Dam|OA|Coo|Ret|Hea|Fan|PumCoo|PumHea)_u|^ove(HeaPumY|Pum|Fan)_u)$")
POINT_VIEWS = ("full", "no_positions")
REPO = Path(__file__).resolve().parents[2]


class Event:
    def __init__(self, path, point_view="full"):
        if point_view not in POINT_VIEWS:
            raise ValueError(point_view)
        path, self.point_view = Path(path), point_view
        self.info = json.loads((path / "event.json").read_text())
        self.data = pd.read_csv(path / "telemetry.csv")
        if not self.data.sim_time_s.diff().dropna().eq(3600).all():
            raise ValueError("telemetry must be hourly and contiguous")
        if self.data.sim_time_s.iloc[-1] != self.info["cutoff_s"]:
            raise ValueError("telemetry does not end at alarm confirmation")
        self.shap = json.loads((path / "shap.json").read_text())
        ctx = REPO / "07_Code" / "contexts" / self.info["building"]
        self.dictionary = json.loads((ctx / "data_dictionary.json").read_text())["columns"]
        self.knowledge = json.loads((ctx / "building_knowledge.json").read_text())
        self.points = {}
        for c in self.data.columns:
            if c == "sim_time_s" or point_view == "no_positions" and POSITIONS.search(c):
                continue
            base, _, q = c.partition(".")
            meta = self.dictionary.get(base, {})
            text = f"Model {q.upper()} of {base}" if q else meta.get("description")
            self.points[c] = {"unit": meta.get("unit"), "description": text}
        check_leaks({"info": self.info, "points": self.points})

    def label(self, i):
        return time_label(self.data.sim_time_s.iloc[i])

    def window(self, start, end):
        labels = [self.label(i) for i in range(len(self.data))]
        a, b = labels.index(start), labels.index(end)
        if b < a:
            raise ValueError("window end before start")
        return a, b + 1

    def compute(self, point, stat, start, end):
        if point not in self.points:
            raise ValueError(f"unknown point {point!r}")
        a, b = self.window(start, end)
        if stat == "usual_mean":           # same clock hours on the previous 7 days
            idx = [i - 24 * d for i in range(a, b) for d in range(1, 8) if i >= 24 * d]
            v = self.data[point].iloc[idx].dropna()
        else:
            v = self.data[point].iloc[a:b]
            if v.isna().any():
                return None
        if stat not in ("usual_mean", "mean", "min", "max", "value"):
            raise ValueError(f"unknown statistic {stat!r}")
        if stat == "value" and b - a != 1:
            raise ValueError("'value' needs a one-hour window")
        if not len(v):
            return None
        x = float({"min": v.min, "max": v.max}.get(stat, v.mean)())
        return round(x, 3) if math.isfinite(x) else None


class Tools:
    """One instance per run: evidence ids and the call budget are never shared between runs."""

    def __init__(self, event, max_calls):
        self.event, self.max_calls = event, max_calls
        self.evidence, self.calls, self.points_read = {}, 0, set()

    def _add(self, point, stat, a, b):
        ev = self.event
        start, end = ev.label(a), ev.label(b - 1)
        value = ev.compute(point, stat, start, end)
        if value is None:
            return None
        item = {"id": f"E{len(self.evidence) + 1:03d}", "point": point, "stat": stat, "start": start, "end": end,
                "unit": ev.points[point]["unit"], "value": value}
        self.evidence[item["id"]] = item
        return item

    def _spend(self):
        if self.calls >= self.max_calls:
            raise RuntimeError("tool-call budget used up")
        self.calls += 1

    def read_points(self, points, view="summary"):
        """summary: mean/min/max of the last 3 h and 24 h and the usual mean of the same clock
        hours on the previous 7 days. hourly: the last 12 hourly values."""
        self._spend()                      # invalid requests also cost one call
        if view not in VIEWS or not isinstance(points, list) or not 1 <= len(points) <= MAX_POINTS_PER_CALL:
            raise ValueError(f"need 1-{MAX_POINTS_PER_CALL} points and a view from {VIEWS}")
        unknown = [p for p in points if p not in self.event.points]
        if unknown:
            raise ValueError(f"unknown points {unknown}")
        n, items = len(self.event.data), []
        for p in dict.fromkeys(points):
            self.points_read.add(p)
            if view == "hourly":
                items += [self._add(p, "value", i, i + 1) for i in range(n - HOURLY_HOURS, n)]
            else:
                items += [self._add(p, s, n - h, n) for h in SUMMARY_HOURS for s in ("mean", "min", "max", "usual_mean")]
        return [i for i in items if i]

    def read_knowledge(self):
        self._spend()
        check_leaks(self.event.knowledge)
        return self.event.knowledge
