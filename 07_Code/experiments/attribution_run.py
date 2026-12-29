"""Run WP2/WP3 conditions on frozen events and store one immutable log per run.

  rules (offline):  python 07_Code/experiments/attribution_run.py --events DIR --out DIR --conditions rules
  live  (paid):     ... --conditions T0 T1 --repeats 3 --live --max-requests N
Live runs need LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in the environment. Existing logs are
kept and skipped, so an interrupted batch can be resumed. Transport errors (HTTP 408/429/5xx,
time-outs, broken streams) say nothing about a condition and hit T1 more often because it sends
more requests: the same request is repeated up to 4 times, and a run that still fails is moved to
provider_errors/ and repeated on the next start. Model answers are never repeated for their content. Order of conditions is shuffled per event.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import threading
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import attribution as at  # noqa: E402
import expert_rules  # noqa: E402
import llm_client  # noqa: E402
import wp2  # noqa: E402
from telemetry import POINT_VIEWS, Event  # noqa: E402

SRC = Path(at.__file__).parent
CONDITIONS = {**at.CONDITIONS, **wp2.CONDITIONS}
CODE = ("attribution.py", "telemetry.py", "report_check.py", "causes.py", "expert_rules.py")


def config(model, point_view="full"):
    code = hashlib.sha256(b"".join((SRC / f).read_bytes().replace(b"\r\n", b"\n") for f in CODE)).hexdigest()[:16]
    return {"model": model, "limits": at.LIMITS, "code": code, "point_view": point_view}


def run_rules(event):
    run = at.Run(event, None, at.LIMITS)
    for step in at.fixed_plan(event.info["building"], event.info["trigger_load"], event.point_view):
        run.query(step)
    return run.finish(expert_rules.report(event.info["building"], run.tools.evidence, event.info["hour"]), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", choices=[*CONDITIONS, "rules"], required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="parallel events; runs of one event stay sequential")
    ap.add_argument("--point-view", choices=POINT_VIEWS, default="full")
    ap.add_argument("--only", nargs="+", help="event ids (pilot)")
    a = ap.parse_args()
    paid = [c for c in a.conditions if c != "rules"]
    if paid and not (a.live and a.max_requests > 0 and llm_client.configured()):
        ap.error("LLM conditions need --live, --max-requests and the LLM_* environment variables")
    cfg = config(llm_client.os.environ["LLM_MODEL"] if paid else None, a.point_view)
    a.out.mkdir(parents=True, exist_ok=True)
    sent, lock, retries, refused = 0, threading.Lock(), [], []

    class LimitReached(Exception):
        """Request limit reached or access refused (no balance, bad key): the run is dropped, not logged."""

    def llm(messages, max_tokens):
        nonlocal sent
        attempts = []
        for attempt in range(4):
            with lock:
                if refused or sent >= a.max_requests:
                    failure = LimitReached()
                    failure.audit = attempts.copy()
                    raise failure
                sent += 1
            try:
                reply = llm_client.chat(messages, max_tokens=max_tokens, timeout=120)
                if attempts:
                    reply["audit"] = attempts + reply.get("audit", [])
                return reply
            except (RuntimeError, OSError) as e:
                attempts.extend(getattr(e, "audit", []))
                e.audit = attempts.copy()
                if re.search(r"HTTP 40[123]", str(e)):      # nothing can succeed any more: stop the batch
                    refused.append(str(e)[:80])
                    failure = LimitReached()
                    failure.audit = attempts.copy()
                    raise failure from e
                if attempt == 3 or not (isinstance(e, OSError) or re.search(r"HTTP (408|429|5\d\d)|stream", str(e))):
                    raise
                with lock:
                    retries.append(type(e).__name__ + ": " + str(e)[:60])
                time.sleep(5 * 2 ** attempt + random.random())

    def one_event(path):
        event = Event(path, a.point_view)
        for rep in range(a.repeats):
            order = list(a.conditions)
            random.Random(f"{path.name}-{rep}").shuffle(order)
            for cond in order:
                if cond == "rules" and rep:
                    continue
                want = cfg if cond != "rules" else config(None, a.point_view)
                if cond in wp2.CONDITIONS:
                    want = {**want, "wp2_prompt": wp2.prompt_hash(cond)}
                target = a.out / f"{path.name}_{cond}_{rep}.json"
                if target.exists() and json.loads(target.read_text())["failure"] == "provider_error":
                    keep = a.out / "provider_errors"
                    keep.mkdir(exist_ok=True)
                    target.rename(keep / f"{target.stem}_{time.time_ns()}.json")
                if target.exists():
                    if json.loads(target.read_text())["config"] != want:
                        raise ValueError(f"{target.name} was made with another configuration; use a new --out")
                    continue
                try:
                    res = run_rules(event) if cond == "rules" else CONDITIONS[cond](event, llm)
                except LimitReached:
                    return
                res = {"event": path.name, "condition": cond, "repeat": rep, "config": want, **res}
                with target.open("x") as f:
                    json.dump(res, f, indent=1)

    paths = sorted(p.parent for p in a.events.glob("*/event.json") if not a.only or p.parent.name in a.only)
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one_event, paths))
    print("request retries:", {x: retries.count(x) for x in set(retries)})
    print("requests sent:", sent, "limit reached" if paid and sent >= a.max_requests else "")
    if refused:
        raise SystemExit(f"stopped, access refused: {refused[0]}. Fix it and start the same command again.")


if __name__ == "__main__":
    main()
