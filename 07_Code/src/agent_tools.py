"""WP3 tool package: the six tools the LLM agent can call (proposal, WP3).

  get_daily_overview     daily mean / peak of each load around a date (from daily_load_summary.csv)
  predict_load           hourly P10 / P50 / P90 of the selected base model (calibrated)
  detect_anomalies       z-scores and detected events for a period
  get_shap_evidence      top-k SHAP attribution of the P50 prediction for a period
  get_hvac_signals       statistics of HVAC measurements / applied control signals (list or values)
  get_building_context   data dictionary or building knowledge

Every tool returns plain JSON-serialisable numbers and names only. Fault labels,
case strata and the BOPTEST case name are never reachable through any tool, and
`check_leaks` runs on every tool output. Time labels use the same convention as
the WP2 evidence ("Apr 22 06:00", start of the hour, simulation calendar of year 2).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import calibration
from context_builder import check_leaks
from detection import detect_events, zscore
from evidence import WEEKDAYS, time_label
from features import available_loads, build_features
from models import MODELS
from splits import make_split_labels

REPO = Path(__file__).resolve().parents[2]
ACTIVE_KW, W_MIN = 0.5, 0.5
DET = {"k": 2.0, "d": 3, "g": 6}
MAX_HOURS = 24 * 7                      # longest period one call may request
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def parse_time(label):
    """'Apr 22 06:00' or 'Apr 22' (-> 00:00) -> positional row number in year 2."""
    parts = str(label).replace(",", " ").split()
    month = MONTHS.index(parts[0][:3].title())
    day = int(parts[1])
    hour = int(parts[2].split(":")[0]) if len(parts) > 2 and ":" in parts[2] else 0
    if not 1 <= day <= MONTH_DAYS[month] or not 0 <= hour <= 23:
        raise ValueError(f"invalid time {label!r}")
    doy = sum(MONTH_DAYS[:month]) + day - 1
    return (365 + doy) * 24 + hour


class ToolBox:
    """Tools for ONE building. The base model is fitted once per load on the training split."""

    def __init__(self, folder, alias, family="mlp", seed=0, synthetic_faults=False, snapshot_root=None, pair_dir=None, arm=None):
        """synthetic_faults=True: tools see the load with the provisional synthetic faults injected
        (validation and test windows); model fitting, calibration and the track record always use the
        fault-free run. HVAC signals stay fault-free (a limitation of synthetic faults)."""
        self.alias, self.family, self.synthetic_faults = alias, family, synthetic_faults
        self.building_prefix = folder.split("_")[0]
        data = REPO / "06_Data" / folder
        self.df = pd.read_csv(data / "timeseries.csv")
        self.daily = pd.read_csv(data / "daily_load_summary.csv")
        k = json.loads((data / "knowledge.json").read_text())
        ts = k["time_series"]
        self.signals = [c for c in ts["measurements"] if not c.startswith("weaSta_") and c in self.df] + \
                       [c for c in ts["applied_controls_returned_by_advance"] if c in self.df]
        ctx = REPO / "07_Code" / "contexts" / alias
        self.dictionary = json.loads((ctx / "data_dictionary.json").read_text())
        self.knowledge = json.loads((ctx / "building_knowledge.json").read_text())
        self.labels = make_split_labels(self.df["sim_time_s"])
        self.X = build_features(self.df)
        self.loads = available_loads(self.df)
        self.seed = seed
        self._fit = {}
        self.rules = {}
        self.snapshot_root = Path(snapshot_root) if snapshot_root else None
        self.pair_rows = None
        if pair_dir is not None:
            if synthetic_faults or arm not in ('normal','fault') or self.snapshot_root is None:
                raise ValueError("A paired case requires a snapshot and an explicit arm")
            path = Path(pair_dir)
            info = json.loads((path/'checked.json').read_text())
            if info['case'] != folder.removeprefix(self.building_prefix+'_') or info['split'] != 'val':
                raise ValueError("Wrong building or non-development pair")
            self.paired = pd.read_csv(path/'loads.csv')
            rows = pd.Index(self.df.sim_time_s).get_indexer(self.paired.time)
            if len(rows)!=96 or rows.min()<0 or not np.all(np.diff(rows)==1) or not self.labels.iloc[rows].eq('val').all():
                raise ValueError("Invalid paired timestamps")
            self.pair_rows, self.arm = rows, arm
            raw = pd.read_csv(path/(arm+'.csv'))
            if not np.array_equal(raw.time, self.paired.time):
                raise ValueError("Paired signals misaligned")
            self.signals = [c for c in self.signals if c in raw.columns and not c.endswith('_activate')]
            # Preserve planned setpoints and reference weather in self.X, not the observed commands.
            for c in self.signals:
                self.df.loc[rows,c] = raw[c].to_numpy()

    # ------------------------------------------------------------------ helpers
    def _model(self, load):
        if load not in self.loads:
            raise ValueError(f"unknown load {load!r}; available: {self.loads}")
        if load not in self._fit:
            y = np.clip(self.df[load].to_numpy(), 0, None)
            tr, va = (self.labels == "train").to_numpy(), (self.labels == "val").to_numpy()
            days = ((self.df["sim_time_s"] - 3600) // 86400 - 365).to_numpy()
            pkw = {"X_context": self.X} if self.family == "lstm" else {}
            if self.snapshot_root:
                from wp1_bundle import load_bundle
                table = pd.read_csv(self.snapshot_root/'dev.csv')
                match = table[(table.building==self.building_prefix) & (table.load==load)
                              & (table.model==self.family) & (table.seed==self.seed)]
                if len(match)!=1:
                    raise ValueError("Expected a unique WP1 snapshot")
                m, meta = load_bundle(self.snapshot_root/match.iloc[0].bundle, self.X.columns)
                if meta['family']!=self.family or meta['seed']!=self.seed or meta['width_floor']!=W_MIN:
                    raise ValueError("Incompatible WP1 snapshot")
                self.rules[load] = dict(zip(('k','d','g'),meta['kdg']))
            else:
                m = MODELS[self.family](seed=self.seed)
                m.fit(self.X[tr], y[tr], inner_val_mask=np.isin(days[tr]%28,[11,12]), **pkw)
                self.rules[load] = DET.copy()
            Pv = m.predict(self.X[va], **pkw)
            oof, prm = calibration.grouped(y[va], Pv, ACTIVE_KW, days[va]//28)
            P_all = np.full((len(y), 3), np.nan)
            if not self.snapshot_root:
                year2 = np.arange(365 * 24, 730 * 24)
                P = m.predict(self.X.iloc[year2], **pkw)
                P_all[year2] = np.column_stack(calibration.apply(prm, *P.T))
            P_all[va] = oof
            y_obs = y
            if self.synthetic_faults:
                import synthetic_faults as sf
                t0 = self.df["sim_time_s"] - 3600
                y2_day, hour = (t0 // 86400 - 365).to_numpy(), (t0 // 3600 % 24).to_numpy()
                act = y[tr][y[tr] > ACTIVE_KW]
                y_obs = sf.inject(y, hour, self.building_prefix, load, y2_day,
                                  float(np.quantile(act, 0.95)) if len(act) else 0.0, float(y[tr].max()))
            if self.pair_rows is not None:
                y_obs = y.copy()
                y_obs[self.pair_rows] = np.maximum(0,self.paired[self.arm+'_'+load].to_numpy())
            self._fit[load] = (m, y_obs, P_all, self.X[tr].mean(), y)
        return self._fit[load]

    def _rows(self, start, end):
        a, b = parse_time(start), parse_time(end) + 1
        if b <= a:
            raise ValueError("end must not be before start")
        if b - a > MAX_HOURS:
            raise ValueError(f"period too long ({b - a} h); at most {MAX_HOURS} h per call")
        if self.snapshot_root and not self.labels.iloc[a:b].eq('val').all():
            raise ValueError('Development validation windows only')
        if self.pair_rows is not None and (a<self.pair_rows[0] or b-1>self.pair_rows[-1]):
            raise ValueError('Outside the paired window')
        return np.arange(a, b)

    @staticmethod
    def _out(obj):
        check_leaks(obj)
        return obj

    # ------------------------------------------------------------------ tools
    def get_daily_overview(self, date, days_before=7):
        r = parse_time(date)
        if self.snapshot_root:
            self._rows(date, date)
            days_before = 0
        day0 = r // 24
        obs = {ld: self._model(ld)[1] for ld in self.loads}
        out = []
        for d in range(day0 - int(days_before), day0 + 1):
            if d < 365:
                continue
            item = {"date": time_label((d * 24 + 1) * 3600).split(" 00:00")[0], "weekday": WEEKDAYS[d % 7]}
            for ld in self.loads:
                v = obs[ld][d * 24:(d + 1) * 24]
                item[f"{ld}_mean"] = round(float(v.mean()), 2)
                item[f"{ld}_peak"] = round(float(v.max()), 2)
            out.append(item)
        return self._out({"unit": "kW", "days": out})

    def predict_load(self, load, start, end):
        rows = self._rows(start, end)
        _, y, P, _, _ = self._model(load)
        return self._out({"load": load, "unit": "kW", "hourly": [
            {"time": time_label(self.df["sim_time_s"].iat[r]), "observed": round(float(y[r]), 3),
             "p10": round(float(P[r, 0]), 3), "p50": round(float(P[r, 1]), 3), "p90": round(float(P[r, 2]), 3)}
            for r in rows]})

    def detect_anomalies(self, load, start, end):
        rows = self._rows(start, end)
        _, y, P, _, _ = self._model(load)
        z = zscore(y[rows], P[rows, 0], P[rows, 1], P[rows, 2], W_MIN)
        ev = detect_events(z, **self.rules[load])
        t = [time_label(self.df["sim_time_s"].iat[r]) for r in rows]
        return self._out({"load": load, "rule": {"z": "(observed - p50) / max(p90 - p10, 0.5 kW)", **self.rules[load]},
                          "max_abs_z": round(float(np.max(np.abs(z))), 2),
                          "hours_outside_p10_p90": int(np.sum((y[rows] < P[rows, 0]) | (y[rows] > P[rows, 2]))),
                          "events": [{"start": t[s], "end": t[e - 1], "duration_h": int(e - s),
                                      "max_abs_z": round(float(np.max(np.abs(z[s:e]))), 2),
                                      "mean_deviation_kw": round(float(np.mean(y[rows][s:e] - P[rows][s:e, 1])), 3)}
                                     for s, e in ev]})

    def get_shap_evidence(self, load, start, end, top_k=5):
        rows = self._rows(start, end)
        m, _, _, train_means, _ = self._model(load)
        Xw = self.X.iloc[rows]
        contrib = shap_contributions(m, self.family, Xw, self.X[self.labels=="train"], self.X)
        mean_abs = contrib.abs().mean().sort_values(ascending=False)
        return self._out({"load": load, "explains": "raw median head before clipping and sorting; not causal", "unit": "kW",
                          "top_features": [{"feature": f, "mean_value": round(float(Xw[f].mean()), 2),
                                            "typical_value": round(float(train_means[f]), 2),
                                            "mean_contribution_kw": round(float(contrib[f].mean()), 3)}
                                           for f in mean_abs.index[:int(top_k)]]})

    def get_hvac_signals(self, start=None, end=None, signals=None):
        if not signals:
            units = self.dictionary["columns"]
            return self._out({"available_signals": [{"name": s, "unit": units.get(s, {}).get("unit"),
                                                     "description": units.get(s, {}).get("description")}
                                                    for s in self.signals]})
        if start is None or end is None:
            raise ValueError("start and end are required when signals are given")
        rows = self._rows(start, end)
        bad = [s for s in signals if s not in self.signals]
        if bad:
            raise ValueError(f"unknown signals {bad}; call without 'signals' to list them")
        out = []
        for s in signals:
            v = self.df[s].to_numpy()[rows]
            history = np.arange(rows[0]-168,rows[0])
            history = history[np.isin(history%24,rows%24)]
            base = self.df[s].to_numpy()[history]
            out.append({"signal": s, "unit": self.dictionary["columns"].get(s, {}).get("unit"),
                        "mean": round(float(np.nanmean(v)), 3), "min": round(float(np.nanmin(v)), 3),
                        "max": round(float(np.nanmax(v)), 3),
                        "previous_7_days_same_hours_mean": round(float(np.nanmean(base)), 3)})
        return self._out({"signals": out})

    def get_model_track_record(self, load, start, end):
        """How the base model usually errs under similar conditions (harness H1).
        Out-of-sample residuals on FAULT-FREE validation weeks only, excluding the 28-day cycle that contains
        the requested period; never test data. Similar = same weekday and hours; and same hours with outdoor
        temperature within 3 K of the period's mean. Validation weeks have no Mondays: for a Monday the
        weekday statistic falls back to all weekdays (Tue-Fri) and says so."""
        rows = self._rows(start, end)
        _, y_obs, P, _, y_clean = self._model(load)
        va = (self.labels == "val").to_numpy()
        cycle = (np.arange(len(va)) // 24 - 365) // 28
        hist = va & ~np.isin(cycle, np.unique(cycle[rows]))
        t0 = np.arange(len(va))                      # positional row -> start of hour
        hour, wd = t0 % 24, (t0 // 24) % 7
        hours, wds = set(hour[rows]), set(wd[rows])
        note = None
        same = hist & np.isin(hour, list(hours)) & np.isin(wd, list(wds))
        if not same.any():
            same = hist & np.isin(hour, list(hours)) & np.isin(wd, [1, 2, 3, 4])
            note = "no validation data for this weekday (validation weeks contain no Mondays); weekdays Tue-Fri used instead"
        t_out = self.df["outdoor_temperature_c"].to_numpy()
        tmean = float(t_out[rows].mean())
        similar_t = hist & np.isin(hour, list(hours)) & (np.abs(t_out - tmean) <= 3)

        current = np.abs(zscore(y_obs[rows], *P[rows].T, W_MIN))
        def stats(mask):
            if not mask.any():
                return None
            res = y_clean[mask] - P[mask, 1]
            z = res / np.maximum(P[mask, 2] - P[mask, 0], W_MIN)
            ranks = np.searchsorted(np.sort(np.abs(z)), current, side="right") / len(z)
            return {"hours": int(mask.sum()),
                    "median_hourly_abs_z_percentile": round(float(100*np.median(ranks)), 2),
                    "reference_days": int(len(np.unique(t0[mask]//24))),
                    "small_reference": bool(len(np.unique(t0[mask]//24))<5), "mean_residual_kw": round(float(res.mean()), 3),
                    "residual_std_kw": round(float(res.std()), 3),
                    "share_outside_p10_p90": round(float(np.mean((y_clean[mask] < P[mask, 0]) | (y_clean[mask] > P[mask, 2]))), 3),
                    "share_abs_z_above_2": round(float(np.mean(np.abs(z) > 2)), 3)}

        hist_rows = np.where(hist)[0]
        zh = zscore(y_clean[hist_rows], P[hist_rows, 0], P[hist_rows, 1], P[hist_rows, 2], W_MIN)
        ev = detect_events(zh, block_id=cycle[hist_rows], **self.rules[load])
        out = {"load": load, "based_on": "model residuals (observed - P50) on validation weeks with normal operation, excluding this period's 4-week cycle",
               "same_weekday_and_hours": stats(same), "same_hours_similar_outdoor_temperature": stats(similar_t),
               "outdoor_temperature_mean_c": round(tmean, 1),
               "false_alarm_events_per_day_normal_operation": round(len(ev) / (len(hist_rows) / 24), 3)}
        if note:
            out["note"] = note
        return self._out(out)

    def get_building_context(self, section):
        if section == "data_dictionary":
            return self._out(self.dictionary)
        if section == "building_knowledge":
            return self._out(self.knowledge)
        raise ValueError("section must be 'data_dictionary' or 'building_knowledge'")


def shap_contributions(model, family, Xw, X_all, context=None):
    """SHAP of the P50 output in kW, as a DataFrame (rows of Xw x feature columns)."""
    if family == "lightgbm":
        raw = model.models[1].booster_.predict(Xw, pred_contrib=True)
        return pd.DataFrame(raw[:, :-1], columns=Xw.columns, index=Xw.index)
    import shap
    import torch
    bg = X_all.sample(50, random_state=0)
    if family in ("mlp","linear_qr","lstm"):
        if family == "linear_qr":
            sv = shap.LinearExplainer(model.models[1], model.pre.transform(bg)).shap_values(model.pre.transform(Xw))
        elif family == "lstm":
            if context is None:
                raise ValueError("LSTM requires contiguous exogenous context")
            Zb = torch.tensor(model._windows(bg,context))
            Zw = torch.tensor(model._windows(Xw,context))
            sv = shap.GradientExplainer(model.net,Zb).shap_values(Zw, rseed=0)
            sv = np.asarray(sv)[...,1].sum(axis=1)*model.y_scale
        else:
            Zb = torch.tensor(model.pre.transform(bg).astype(np.float32))
            Zw = torch.tensor(model.pre.transform(Xw).astype(np.float32))
            sv = shap.DeepExplainer(model.net, Zb).shap_values(Zw, check_additivity=False)
            sv = np.asarray(sv)
            sv = (sv[..., 1] if sv.ndim == 3 and sv.shape[-1] == 3 else sv[1]) * model.y_scale
        enc_cols = [c for c in Xw.columns if c != "hour"] + ["hour_sin", "hour_cos"]
        df = pd.DataFrame(sv, columns=enc_cols, index=Xw.index)
        df["hour"] = df.pop("hour_sin") + df.pop("hour_cos")
        return df[list(Xw.columns)]
    raise NotImplementedError(f"SHAP tool not implemented for {family}")


TOOL_SPECS = [
    {"name": "get_daily_overview",
     "description": "Daily mean and peak of every load (kW) for a date and the days before it. Use it first to see whether a day is unusual.",
     "parameters": {"type": "object", "properties": {
         "date": {"type": "string", "description": "Day label like 'Apr 22'"},
         "days_before": {"type": "integer", "description": "How many previous days to include (default 7)"}},
         "required": ["date"], "additionalProperties": False}},
    {"name": "predict_load",
     "description": "Hourly observed load and the model's P10/P50/P90 prediction (kW) for a period of at most 168 hours.",
     "parameters": {"type": "object", "properties": {
         "load": {"type": "string", "description": "Load column, e.g. 'heating_kw'"},
         "start": {"type": "string", "description": "Start hour like 'Apr 22 00:00'"},
         "end": {"type": "string", "description": "End hour (inclusive) like 'Apr 22 23:00'"}},
         "required": ["load", "start", "end"], "additionalProperties": False}},
    {"name": "detect_anomalies",
     "description": "Normalized deviations z = (observed - P50) / max(P90 - P10, 0.5 kW) and events under the returned per-load persistence rule in a period of at most 168 hours.",
     "parameters": {"type": "object", "properties": {
         "load": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}},
         "required": ["load", "start", "end"], "additionalProperties": False}},
    {"name": "get_shap_evidence",
     "description": "Which model inputs drove the P50 prediction in a period: top features with their mean value, typical (training) value and mean contribution in kW.",
     "parameters": {"type": "object", "properties": {
         "load": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
         "top_k": {"type": "integer", "description": "Number of features (default 5)"}},
         "required": ["load", "start", "end"], "additionalProperties": False}},
    {"name": "get_hvac_signals",
     "description": "HVAC measurements and applied control signals. Call without arguments to list the available signals; with signals, start and end to get mean/min/max and the mean of the same hours over the previous 7 days.",
     "parameters": {"type": "object", "properties": {
         "start": {"type": "string"}, "end": {"type": "string"},
         "signals": {"type": "array", "items": {"type": "string"}}},
         "required": [], "additionalProperties": False}},
    {"name": "get_building_context",
     "description": "Building documentation: 'data_dictionary' (meaning and unit of every column) or 'building_knowledge' (building, HVAC system, control rules, load composition).",
     "parameters": {"type": "object", "properties": {
         "section": {"type": "string", "enum": ["data_dictionary", "building_knowledge"]}},
         "required": ["section"], "additionalProperties": False}},
]

TRACK_RECORD_SPEC = {
    "name": "get_model_track_record",
    "description": "How the prediction model usually deviates under similar conditions (same weekday and hours; same hours at similar outdoor temperature), measured on normal operation, plus how often the detector raises false alarms. Use it to judge whether a deviation is typical for the model or unusual.",
    "parameters": {"type": "object", "properties": {
        "load": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}},
        "required": ["load", "start", "end"], "additionalProperties": False}}
