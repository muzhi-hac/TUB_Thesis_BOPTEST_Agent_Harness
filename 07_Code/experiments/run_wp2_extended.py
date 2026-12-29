"""WP2 option: a third condition with the EXTENDED building knowledge, on the same locked bundles.

Same bundles, same prompt skeleton, same dictionary; only the knowledge block is the
extended file (context_extended.py). Debugging only until model and knowledge scope are decided.

Run from the repo root (needs LLM_* environment variables):
  python 07_Code/experiments/run_wp2_extended.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "07_Code" / "src"))
import fidelity  # noqa: E402
import llm_client  # noqa: E402
from prompts import build_messages, relevant_dictionary  # noqa: E402

W = REPO / "07_Code" / "wp2"
COND = "knowledge_extended"


def main():
    man = pd.read_csv(W / "manifest.csv")
    rows = []
    for _, c in man.iterrows():
        bundle = json.loads((W / "bundles" / f"{c.case_id}.json").read_text())
        dd = json.loads((REPO / "07_Code" / "contexts" / c.building / "data_dictionary.json").read_text())
        bk = json.loads((REPO / "07_Code" / "contexts" / c.building / "building_knowledge_extended.json").read_text())
        ddr = relevant_dictionary(dd, bundle)
        msgs = build_messages(bundle, ddr, bk)
        (W / "prompts" / f"{c.case_id}_{COND}.json").write_text(json.dumps(msgs, indent=1))
        row = {"case_id": c.case_id, "condition": COND, "prompt_chars": sum(len(m["content"]) for m in msgs)}
        t0 = time.perf_counter()
        try:
            r = llm_client.chat(msgs, max_tokens=4000)
        except Exception as e:
            row["audit"] = json.dumps(getattr(e, "audit", []))
            row["error"] = str(e)[:200]
            rows.append(row)
            print(c.case_id, "ERROR", row["error"], flush=True)
            continue
        row["audit"] = json.dumps(r.get("audit", []))
        row["latency_s"] = round(time.perf_counter() - t0, 1)
        (W / "outputs" / f"{c.case_id}_{COND}.md").write_text(r["text"])
        f = fidelity.check(r["text"], bundle, ddr, bk)
        row.update({"model": r["model"], "usage_input_tokens": r["usage"].get("input_tokens"),
                    "usage_output_tokens": r["usage"].get("output_tokens"),
                    "fidelity_n_claims": f["n_claims"], "fidelity_n_supported": f["n_supported"],
                    "fidelity_fidelity": f["fidelity"]})
        rows.append(row)
        print(c.case_id, "ok", row["latency_s"], "s", flush=True)
    pd.DataFrame(rows).to_csv(W / "runs_extended.csv", index=False)


if __name__ == "__main__":
    main()
