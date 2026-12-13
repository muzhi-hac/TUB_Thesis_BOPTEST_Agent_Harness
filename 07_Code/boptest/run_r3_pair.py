"""Residential R3 development pilot. Use the local SSH forward or run inside WSL."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from reproduce_check import CASES, REPO, payload

START = (365 + 11 * 28 + 14) * 86400
WARMUP = 7 * 86400
HOURS = 72
RECOVERY = 24
POINT = "oveHeaPumY"
HEAT = "reaQHeaPumCon_y"


def command(hour, fault):
    if fault and hour < HOURS:
        return {POINT + "_activate": 1, POINT + "_u": 0.0}
    return {POINT + "_activate": 0}


def simulate(session, url, fault):
    case = CASES["residential"][0]
    tid = payload(session.post(f"{url}/testcases/{case}/select", timeout=600))["testid"]

    def call(method, name, data=None):
        return payload(session.request(method, f"{url}/{name}/{tid}", json=data, timeout=600))

    try:
        points = call("GET", "inputs")
        if not all(POINT + suffix in points for suffix in ("_activate", "_u")):
            raise ValueError("Heat pump override is absent from simulator inputs")
        call("PUT", "scenario", {"electricity_price": "constant"})
        call("PUT", "step", {"step": 3600})
        call("PUT", "initialize", {"start_time": START, "warmup_period": WARMUP})
        rows = []
        for h in range(HOURS + RECOVERY):
            row = call("POST", "advance", command(h, fault))
            if row["time"] != START + (h + 1) * 3600:
                raise ValueError(f"Unexpected simulation clock at hour {h}")
            rows.append(row)
        return pd.DataFrame(rows)
    finally:
        session.put(f"{url}/stop/{tid}", timeout=60).raise_for_status()


def compare(normal, fault):
    for frame, injected in [(normal, False), (fault, True)]:
        if not np.array_equal(frame.time, START + 3600 * np.arange(1, HOURS + RECOVERY + 1)):
            raise ValueError("Missing or misaligned timestamps")
        if not np.isfinite(frame[HEAT]).all():
            raise ValueError("Invalid heat output")
        expected = (np.arange(len(frame)) < HOURS) & injected
        if not np.array_equal(frame[POINT + "_activate"], expected):
            raise ValueError("Override activation or release mismatch")
    if not np.allclose(fault[POINT + "_u"].iloc[:HOURS], 0):
        raise ValueError("Override value mismatch")
    if not np.allclose(normal.weaSta_reaWeaTDryBul_y, fault.weaSta_reaWeaTDryBul_y):
        raise ValueError("Weather mismatch")
    delta = (fault[HEAT].to_numpy() - normal[HEAT].to_numpy()) / 1000
    if delta[:HOURS].sum() >= 0:
        raise ValueError("No reduction in heat output; inspect the raw traces")
    return {"fault_delta_kwh_hourly_estimate": float(delta[:HOURS].sum()),
            "recovery_delta_kwh_hourly_estimate": float(delta[HOURS:].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18000, help="18000 via SSH; 8000 in WSL")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    out = REPO / "06_Data" / "pilots" / datetime.now(timezone.utc).strftime("R3_%Y%m%dT%H%M%SZ")
    with requests.Session() as session:
        session.trust_env = False
        version = payload(session.get(url + "/version", timeout=10))
        out.mkdir(parents=True, exist_ok=False)
        print(out, flush=True)
        normal = simulate(session, url, False)
        normal.to_csv(out / "normal.csv", index=False)
        fault = simulate(session, url, True)
        fault.to_csv(out / "fault.csv", index=False)
        result = dict(case="R3", split="val", version=version, start_s=START,
                      warmup_s=WARMUP, step_s=3600, fault_h=HOURS, recovery_h=RECOVERY,
                      **compare(normal, fault))
        (out / "summary.json").write_text(json.dumps(result, indent=2))
        print(result)


if __name__ == "__main__":
    main()
