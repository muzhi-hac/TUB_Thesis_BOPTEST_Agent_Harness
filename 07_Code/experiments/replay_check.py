"""Acceptance check: replay stored runs without calling a model.

For every log: feed the stored answers back into the same workflow, then compare the queries, the evidence and the
report with the log, and recompute every cited value from the frozen event. Any difference is listed.
Usage: python 07_Code/experiments/replay_check.py --events DIR --runs DIR [--limit N]
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "07_Code" / "src"), str(REPO / "07_Code" / "experiments")]
import attribution as at  # noqa: E402
from attribution_score import CachedEvent  # noqa: E402
from report_check import check  # noqa: E402
import wp2  # noqa: E402

CONDITIONS = {**at.CONDITIONS, **wp2.CONDITIONS}


def replay(log, event):
    answers = iter([e for e in log["log"] if e["type"] == "llm"])

    def llm(messages, max_tokens):
        e = next(answers)
        a, b = e["reported_usage"]
        return {"text": e["text"], "usage": {"input_tokens": a, "output_tokens": b}, "model": e["model"]}

    try:
        new = CONDITIONS[log["condition"]](event, llm)
    except StopIteration:
        # The stored run ended at the time limit; a replay takes no time and would ask once more.
        return ["time limit"] if log["failure"] == "budget" and log["wall_s"] > 240 else ["extra request"]
    steps = lambda r: [(e["request"], e["view"]) for e in r["log"] if e["type"] == "tool"]
    bad = [k for k, a, b in (("queries", steps(new), steps(log)), ("evidence", new["evidence"], log["evidence"]), ("report", new["report"], log["report"]),
                             ("failure", new["failure"], log["failure"])) if json.loads(json.dumps(a)) != json.loads(json.dumps(b))]
    if new["report"] and check(new["report"], event, new["evidence"]) != check(log["report"], event, log["evidence"]):
        bad.append("score")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    n, timed, wrong, cache = 0, 0, [], {}
    for f in sorted(a.runs.glob("*.json"))[:a.limit]:
        log = json.loads(f.read_text())
        if log["condition"] not in CONDITIONS or log["failure"] == "provider_error":
            continue
        key = log["event"], log["config"]["point_view"]
        ev = cache.get(key) or cache.setdefault(key, CachedEvent(a.events / log["event"], key[1]))
        n += 1
        bad = replay(log, ev)
        if bad == ["time limit"]:
            timed += 1
        elif bad:
            wrong.append((f.name, bad))
    print(f"{a.runs.name}: {n} runs replayed, {len(wrong)} differ, {timed} ended at the time limit and cannot be replayed to the end", wrong[:8])
    sys.exit(bool(wrong) or not n)
