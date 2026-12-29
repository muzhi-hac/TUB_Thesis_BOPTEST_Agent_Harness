"""Offline transport checks: no API keys or external requests."""
import io
import json
import sys
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import llm_client as client


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    for k, v in dict(LLM_WIRE_API="responses", LLM_MODEL="fake", LLM_STREAM="0",
                     LLM_API_KEY="dummy-secret", LLM_BASE_URL="https://test.invalid/v1",
                     LLM_REASONING_EFFORT="medium").items():
        monkeypatch.setenv(k, v)


def response(body, stream=False):
    data = json.dumps(body)
    if stream:
        event = "response." + body.get("status", "completed")
        data = "data: " + json.dumps({"type": event, "response": body}) + "\n"
    f = io.BytesIO(data.encode())
    f.headers = {"Content-Type": "text/event-stream" if stream else "application/json",
                 "x-request-id": "req_test", "Set-Cookie": "private"}
    f.status = 200
    f.getcode = lambda: 200
    return f


@pytest.mark.parametrize("stream,effort,cached", [(True, "max", 0), (False, "medium", 128),
                                                  (False, None, None)])
def test_responses_audit(stream, effort, cached):
    body = dict(model="fake", id="body_id", usage={}, output=[])
    if effort:
        body["reasoning"] = {"effort": effort}
    if cached is not None:
        body["usage"]["input_tokens_details"] = {"cached_tokens": cached}
    with patch("urllib.request.urlopen", return_value=response(body, stream)) as send:
        reply = client.chat([dict(role="user", content="hello")])
        assert json.loads(send.call_args.args[0].data)["reasoning"]["effort"] == "medium"
        assert send.call_count == 1
    entry, = reply["audit"]
    assert entry["x_request_id"] == "req_test"
    assert entry["cached_tokens"] == cached
    assert not any(x in str(entry) for x in ("dummy-secret", "private", "test.invalid"))
    assert ("mismatch" in entry.values()) == (effort == "max")


def test_chat_audit(monkeypatch):
    monkeypatch.setenv("LLM_WIRE_API", "chat")
    data = dict(choices=[{"message": {"content": "ok"}}],
                usage={"prompt_tokens_details": {"cached_tokens": 12}})
    with patch("urllib.request.urlopen", return_value=response(data)) as send:
        r = client.chat([])
        assert json.loads(send.call_args.args[0].data)["reasoning_effort"] == "medium"
        assert r["audit"][0]["cached_tokens"] == 12


def test_attempts():
    err = urllib.error.HTTPError("https://test.invalid", 400, "bad",
                                 {"x-request-id": "req_first"}, io.BytesIO(b"stream_required"))
    with patch("urllib.request.urlopen", side_effect=[err, response({"output": []}, True)]):
        r = client.chat([])
    assert [a["x_request_id"] for a in r["audit"]] == ["req_first", "req_test"]


@pytest.mark.parametrize("stream", [False, True])
def test_incomplete_usage(stream):
    data = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 10, "output_tokens": 20}}
    with patch("urllib.request.urlopen", return_value=response(data, stream)), pytest.raises(RuntimeError) as err:
        client.chat([])
    entry, = err.value.audit
    assert not entry["ok"]
    assert entry["incomplete_reason"] == "max_output_tokens"
    assert (entry["input_tokens"], entry["output_tokens"]) == (10, 20)


def test_agent_multiple_turns(monkeypatch):
    import agent
    monkeypatch.delenv("LLM_REASONING_EFFORT")
    call = {"type": "function_call", "call_id": "c1", "name": "missing", "arguments": "{}"}
    first = response({"output": [call]})
    last = response({"output": []})
    last.headers["x-request-id"] = "req_last"
    with patch("urllib.request.urlopen", side_effect=[first, last]) as send:
        result = agent.run("test", object())
    logs = [entry for entry in result["log"] if entry["type"] == "llm"]
    assert [entry["audit"][0]["x_request_id"] for entry in logs] == ["req_test", "req_last"]
    assert all(json.loads(c.args[0].data)["reasoning"]["effort"] == "medium"
               for c in send.call_args_list)
