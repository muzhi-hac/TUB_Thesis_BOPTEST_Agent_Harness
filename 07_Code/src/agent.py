"""WP3 vanilla tool-calling agent (proposal, WP3 step 1).

Deliberately minimal: clear tool descriptions, a short task prompt, full logging,
and step / tool-call / wall-time limits. No output schema, no verification, no
workflow constraints: those are the harness mechanisms added later.

Uses the OpenAI Responses API (function tools) through llm_client's settings
(LLM_BASE_URL, LLM_API_KEY, LLM_MODEL); the API key never appears in a log.
"""
import json
import os
import time

import llm_client
from agent_tools import TOOL_SPECS

SYSTEM = ("You are an assistant that analyses building energy data for a facility operator. "
          "You can call tools to look at the data of one building. Answer in plain language.")

LIMITS = {"max_llm_calls": 10, "max_tool_calls": 15, "max_wall_s": 360}


def _tools(specs=TOOL_SPECS):
    return [{"type": "function", **spec} for spec in specs]


def run(task, toolbox, limits=LIMITS, max_output_tokens=3000, config=None, max_revisions=2):
    """Run one task. Returns the final text plus a full log of every model and tool call.

    config (harness): {"tools": [...specs], "system_extra": str, "checks": [fn(final, log) -> feedback|None]}.
    A final answer that fails a check is sent back with the feedback, at most `max_revisions` times.
    No config = the vanilla agent."""
    config = config or {"tools": TOOL_SPECS, "system_extra": "", "checks": []}
    system = SYSTEM + ("\n" + config["system_extra"] if config["system_extra"] else "")
    allowed = {s["name"] for s in config["tools"]}
    revisions = 0
    t_start = time.perf_counter()
    inputs = [{"role": "user", "content": task}]
    log, usage = [], {"input_tokens": 0, "output_tokens": 0}
    final, stop = "", "unknown"
    n_tool = 0
    for step in range(limits["max_llm_calls"]):
        if time.perf_counter() - t_start > limits["max_wall_s"]:
            stop = "timeout"
            break
        body = {"model": os.environ["LLM_MODEL"], "instructions": system, "input": inputs,
                "tools": _tools(config["tools"]), "max_output_tokens": max_output_tokens}
        t0 = time.perf_counter()
        try:
            out = llm_client._post("/responses", body, timeout=180)
        except Exception as e:                       # one retry, then give up
            log.append({"type": "llm_error", "step": step, "audit": getattr(e, "audit", []), "error": str(e)[:300]})
            try:
                out = llm_client._post("/responses", body, timeout=180)
            except Exception as e2:
                log.append({"type": "llm_error", "step": step, "audit": getattr(e2, "audit", []), "error": str(e2)[:300]})
                stop = "llm_error"
                break
        u = out.get("usage", {})
        usage["input_tokens"] += u.get("input_tokens", 0)
        usage["output_tokens"] += u.get("output_tokens", 0)
        items = out.get("output", [])
        calls = [it for it in items if it.get("type") == "function_call"]
        text = "".join(c.get("text", "") for it in items if it.get("type") == "message"
                       for c in it.get("content", []) if c.get("type") == "output_text")
        log.append({"type": "llm", "step": step, "latency_s": round(time.perf_counter() - t0, 2),
                    "usage": u, "audit": out.get("audit", []), "n_function_calls": len(calls), "text": text})
        # keep the model's own items (function calls, messages) in the conversation; drop reasoning items
        inputs += [it for it in items if it.get("type") in ("function_call", "message")]
        if not calls:
            feedback = next((f for f in (chk(text, log) for chk in config["checks"]) if f), None)
            if feedback and revisions < max_revisions:
                revisions += 1
                log.append({"type": "harness_feedback", "step": step, "feedback": feedback})
                inputs.append({"role": "user", "content": feedback})
                continue
            final, stop = text, ("answered" if not feedback else "answered_failing_check")
            break
        for c in calls:
            if n_tool >= limits["max_tool_calls"]:
                break
            args = None
            n_tool += 1
            name = c.get("name")
            t1 = time.perf_counter()
            try:
                args = json.loads(c.get("arguments") or "{}")
                fn = getattr(toolbox, name) if name in allowed else None
                if fn is None:
                    raise ValueError(f"unknown tool {name!r}")
                result, ok = fn(**args), True
            except Exception as e:
                args = args if args is not None else c.get("arguments")
                result, ok = {"error": str(e)[:300]}, False
            output = json.dumps(result, ensure_ascii=False)
            log.append({"type": "tool", "step": step, "name": name, "args": args, "ok": ok,
                        "latency_s": round(time.perf_counter() - t1, 2), "output": result})
            inputs.append({"type": "function_call_output", "call_id": c.get("call_id"), "output": output})
        if n_tool >= limits["max_tool_calls"]:
            stop = "tool_limit"
            break
    else:
        stop = "step_limit"
    return {"final": final, "stop": stop, "usage": usage, "n_tool_calls": n_tool, "revisions": revisions,
            "n_llm_calls": sum(1 for e in log if e["type"] == "llm"),
            "wall_s": round(time.perf_counter() - t_start, 1), "log": log}
