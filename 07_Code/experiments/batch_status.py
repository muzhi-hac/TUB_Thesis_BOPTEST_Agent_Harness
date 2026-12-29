"""Progress of a run directory: finished runs, failures and median time per condition (no labels used)."""
import json
import sys
from pathlib import Path

import pandas as pd

rows = []
for d in sys.argv[1:]:
    for f in Path(d).glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except (ValueError, FileNotFoundError):   # still being written, or just archived by the runner
            continue
        rows.append(dict(batch=Path(d).name, condition=r["condition"], failure=r["failure"] or "ok", wall_s=r["wall_s"],
                         errors=sum(e["type"] == "llm_error" for e in r["log"])))
t = pd.DataFrame(rows)
print(t.groupby(["batch", "condition", "failure"]).agg(runs=("wall_s", "size"), wall_s=("wall_s", "median")).to_string())
