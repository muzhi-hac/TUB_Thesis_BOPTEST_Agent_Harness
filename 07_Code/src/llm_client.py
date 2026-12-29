"""Minimal OpenAI-compatible chat client (standard library only).

Configured through environment variables, so no key is ever stored in the repo:
    LLM_BASE_URL          e.g. https://api.openai.com/v1  or a local server
    LLM_API_KEY
    LLM_MODEL
    LLM_WIRE_API          optional: "responses" for POST /responses (default chat)
    LLM_STREAM            optional: "1" to stream /responses
    LLM_REASONING_EFFORT  optional: default "medium" for Responses ("off" opts out);
                          explicit opt-in for Chat (e.g. "medium")
Nothing is sent unless LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL are set and the
caller explicitly asks for a call.
"""
import json
import os
import urllib.error
import urllib.request


def configured():
    return all(os.environ.get(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))


def _header(headers, name):
    if not headers:
        return None
    val = headers.get(name)
    if val is not None:
        return val
    items = getattr(headers, "items", None)
    if callable(items):
        target = name.lower()
        for k, v in items():
            if k.lower() == target:
                return v
    return None


def _x_request_id(headers):
    val = _header(headers, "x-request-id")
    if isinstance(val, str):
        val = val.strip()
        return val or None
    return None


def _reasoning_effort(is_responses):
    raw = os.environ.get("LLM_REASONING_EFFORT")
    if raw is None or not raw.strip():
        return "medium" if is_responses else None
    val = raw.strip().lower()
    return None if val == "off" else val


def _extract_effort(payload):
    if not isinstance(payload, dict):
        return None
    reasoning = payload.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort"):
        return str(reasoning["effort"]).strip().lower() or None
    if payload.get("reasoning_effort"):
        return str(payload["reasoning_effort"]).strip().lower() or None
    return None


def _extract_cached_tokens(usage):
    if not isinstance(usage, dict):
        return None
    for key in ("input_tokens_details", "prompt_tokens_details"):
        details = usage.get(key)
        if isinstance(details, dict) and "cached_tokens" in details:
            val = details["cached_tokens"]
            return val if type(val) is int and val >= 0 else None
    if "cached_tokens" in usage:
        val = usage["cached_tokens"]
        return val if type(val) is int and val >= 0 else None
    return None


def _match_status(requested, returned):
    if requested is None or returned is None:
        return "unreported"
    return "match" if returned == requested else "mismatch"


def _audit_entry(
    attempt,
    path,
    stream,
    http_status,
    x_request_id,
    requested_model,
    requested_effort,
    out=None,
    ok=False,
    error=None,
):
    out_dict = out if isinstance(out, dict) else {}
    ret_model = out_dict.get("model")
    if not isinstance(ret_model, str) or not ret_model:
        ret_model = None
    ret_effort = _extract_effort(out_dict)
    usage = out_dict.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    details = out_dict.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    counts = {}
    for key, alias in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
        value = usage.get(key, usage.get(alias))
        counts[key] = value if type(value) is int and value >= 0 else None
    return {
        "attempt": attempt,
        "path": path,
        "stream": bool(stream),
        "http_status": http_status,
        "x_request_id": x_request_id,
        "requested_model": requested_model,
        "returned_model": ret_model,
        "model_match": _match_status(requested_model, ret_model),
        "requested_effort": requested_effort,
        "returned_effort": ret_effort,
        "effort_match": _match_status(requested_effort, ret_effort),
        "cached_tokens": _extract_cached_tokens(out_dict.get("usage")),
        **counts,
        "incomplete_reason": reason if isinstance(reason, str) and reason in ("max_output_tokens", "content_filter") else None,
        # Transport success is not protocol conformance. Never filter trials here.
        "ok": ok,
        "error": error,
    }


def read_stream(response):
    """Use the terminal event; never treat a partial response as successful."""
    for line in response:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        line = line.strip()
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if raw == "[DONE]":
            break
        event = json.loads(raw)
        if event.get("type") == "response.completed":
            return event["response"]
        if event.get("type") in {"response.failed", "response.incomplete", "error"}:
            err = RuntimeError("Responses stream failed or incomplete")
            if isinstance(event.get("response"), dict):
                err._response = event["response"]
            raise err
    raise RuntimeError("Responses stream closed before completion")


def _post(path, body, timeout):
    if path == "/responses" and "reasoning" not in body:
        effort = _reasoning_effort(True)
        if effort:
            body = dict(body, reasoning={"effort": effort})
    url = os.environ["LLM_BASE_URL"].rstrip("/") + path
    stream = (path == "/responses" and os.getenv("LLM_STREAM", "0") == "1") or bool(
        isinstance(body, dict) and body.get("stream")
    )
    req_model = body.get("model") if isinstance(body, dict) else None
    if not isinstance(req_model, str) or not req_model:
        req_model = None
    req_effort = _extract_effort(body)
    audit = []
    for attempt in range(2):
        payload = dict(body, stream=True) if stream else body
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "User-Agent": "thesis-llm-client/0.2",
                "Authorization": "Bearer " + os.environ["LLM_API_KEY"],
            },
        )
        http_status = None
        req_id = None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                http_status = getattr(r, "status", None)
                if http_status is None and hasattr(r, "getcode"):
                    http_status = r.getcode()
                req_id = _x_request_id(r.headers)
                if "text/event-stream" in (_header(r.headers, "Content-Type") or "").lower():
                    out = read_stream(r)
                else:
                    out = json.loads(r.read())
                if not isinstance(out, dict):
                    raise RuntimeError("Invalid model response")
                if out.get("status") in {"failed", "incomplete"}:
                    err = RuntimeError("Incomplete model response")
                    audit.append(_audit_entry(
                        attempt + 1, path, stream, http_status, req_id,
                        req_model, req_effort, out=out, ok=False, error=str(err),
                    ))
                    err.audit = audit
                    raise err
                audit.append(_audit_entry(
                    attempt + 1, path, stream, http_status, req_id,
                    req_model, req_effort, out=out, ok=True,
                ))
                return dict(out, audit=audit)
        except urllib.error.HTTPError as e:
            req_id = _x_request_id(e.headers)
            retry = (
                not attempt
                and not stream
                and path == "/responses"
                and e.code == 400
                and b"stream_required" in e.read(4096)
            )
            msg = "stream_required" if retry else f"HTTP {e.code} from {path}"
            audit.append(_audit_entry(
                attempt + 1, path, stream, e.code, req_id,
                req_model, req_effort, ok=False, error=msg,
            ))
            if retry:
                stream = True
                continue
            err = RuntimeError(msg)
            err.audit = audit
            raise err from None
        except Exception as e:
            if not hasattr(e, "audit"):
                resp_obj = getattr(e, "_response", None)
                if hasattr(e, "_response"):
                    delattr(e, "_response")
                err_msg = type(e).__name__
                audit.append(_audit_entry(
                    attempt + 1, path, stream, http_status, req_id,
                    req_model, req_effort,
                    out=resp_obj if isinstance(resp_obj, dict) else None,
                    ok=False, error=err_msg,
                ))
                e.audit = audit
            raise


def chat(messages, temperature=0.0, max_tokens=1200, timeout=180):
    """LLM_WIRE_API=responses switches to the OpenAI Responses API (POST /responses)."""
    if os.environ.get("LLM_WIRE_API") == "responses":
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {
            "model": os.environ["LLM_MODEL"],
            "instructions": system,
            "input": [m for m in messages if m["role"] != "system"],
            "max_output_tokens": max_tokens,
        }
        out = _post("/responses", body, timeout)
        text = "".join(
            c.get("text", "")
            for item in out.get("output", [])
            if item.get("type") == "message"
            for c in item.get("content", [])
            if c.get("type") == "output_text"
        )
        return {
            "text": text,
            "usage": out.get("usage", {}),
            "model": out.get("model"),
            "audit": out.get("audit", []),
        }
    body = {
        "model": os.environ["LLM_MODEL"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    effort = _reasoning_effort(is_responses=False)
    if effort is not None:
        body["reasoning_effort"] = effort
    out = _post("/chat/completions", body, timeout)
    try:
        text = out["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        e.audit = out.get("audit", [])
        raise
    return {
        "text": text,
        "usage": out.get("usage", {}),
        "model": out.get("model"),
        "audit": out.get("audit", []),
    }
