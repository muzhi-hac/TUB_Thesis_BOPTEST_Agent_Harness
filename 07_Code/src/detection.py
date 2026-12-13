"""Detection test (WP1): normalized residual, event rules, event matching.

z_t = (y_t - P50_t) / max(P90_t - P10_t, w_min)
An event is raised when |z| > k for at least d consecutive hours; events closer
than g hours are merged. The floor w_min prevents near-zero hours (interval
width ~ 0) from producing huge z values out of numerical noise.
"""
import numpy as np


def zscore(y, p10, p50, p90, w_min):
    width = np.maximum(np.asarray(p90) - np.asarray(p10), w_min)
    return (np.asarray(y) - np.asarray(p50)) / width


def detect_events(z, k, d, g, block_id=None):
    """Return a list of (start, end_exclusive) index pairs.

    block_id: optional array; runs never continue across a change of block
    (e.g. two test weeks that are not adjacent in time).
    """
    flag = np.abs(np.asarray(z)) > k
    n = len(flag)
    block = np.zeros(n, int) if block_id is None else np.asarray(block_id)
    runs, i = [], 0
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1] and block[j + 1] == block[i]:
                j += 1
            if j - i + 1 >= d:
                runs.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] < g and block[s] == block[merged[-1][0]]:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def match_events(detected, true_windows, tolerance_after=24, block_id=None, duration=1):
    """One-to-one overlap matching for half-open hourly events.

    Prefer ongoing faults to recovery windows, then earliest deadline.
    Extra alarms count against precision; report duplicates separately.
    As before, alarms already active at onset count as overlaps.
    """
    block = None if block_id is None else np.asarray(block_id)
    hits = set()
    duplicates = recovery = 0
    delays = []
    for s, e in sorted(detected):
        confirmed = s + duration - 1
        candidates = []
        for i, (ts, te) in enumerate(true_windows):
            if block is not None and block[s] != block[ts]:
                continue
            if confirmed < te + tolerance_after and e > ts:
                candidates.append((confirmed >= te, te, i))
        available = [c for c in candidates if c[2] not in hits]
        if available:
            late, _, idx = min(available)
            hits.add(idx)
            recovery += int(late)
            if not late:
                delays.append(max(0, confirmed + 1 - true_windows[idx][0]))
        elif candidates:
            duplicates += 1

    n, m, tp = len(true_windows), len(detected), len(hits)
    return {"recall": tp / n if n else np.nan,
            "precision": tp / m if m else np.nan,
            "f1": 2 * tp / (n + m) if n else np.nan,
            "false_alarms": m - tp, "duplicate_alarms": duplicates,
            "recovery_only": recovery,
            "recall_6h": sum(t <= 6 for t in delays) / n if n else np.nan,
            "recall_24h": sum(t <= 24 for t in delays) / n if n else np.nan,
            "median_delay_h": float(np.median(delays)) if delays else np.nan,
            "recall_during_fault": (tp - recovery) / n if n else np.nan}
