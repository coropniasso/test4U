"""Ollama と Claude の呼び出し部分のテスト。通信はしない（偽の HTTP 応答・偽のクライアントを使う）。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from fakes import draft_for_seqs
from kijun.config import ClaudeConfig, OllamaConfig
from kijun.minutes.llm import ClaudeLLM, LLMError, LLMUnavailable, OllamaLLM
from kijun.minutes.models import MinutesDraft

GOOD = draft_for_seqs([1, 2]).model_dump_json()


def _ollama(handler) -> OllamaLLM:
    return OllamaLLM(OllamaConfig(), transport=httpx.MockTransport(handler))


def test_ollama_payload_and_parse():
    seen = {}

    def handler(req: httpx.Request):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"message": {"content": GOOD}, "prompt_eval_count": 100})

    out = _ollama(handler).generate("sys", "user", MinutesDraft)
    assert out.title == "題名"
    body = seen["body"]
    assert body["model"] == "qwen3:14b"
    assert body["keep_alive"] == 0 and body["stream"] is False and body["think"] is False
    assert body["options"]["num_ctx"] == 16384
    assert body["format"]["type"] == "object" and "$defs" not in json.dumps(body["format"])
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_ollama_retries_once_on_broken_json():
    responses = iter(["{壊れた", GOOD])

    def handler(req):
        return httpx.Response(200, json={"message": {"content": next(responses)}})

    assert _ollama(handler).generate("s", "u", MinutesDraft).title == "題名"


def test_ollama_gives_up_after_two_broken_outputs():
    def handler(req):
        return httpx.Response(200, json={"message": {"content": "{}"}})

    with pytest.raises(LLMError):
        _ollama(handler).generate("s", "u", MinutesDraft)


def test_ollama_check_available_model_missing():
    def handler(req):
        return httpx.Response(200, json={"models": [{"name": "llama3:8b", "model": "llama3:8b"}]})

    with pytest.raises(LLMUnavailable, match="ollama pull qwen3:14b"):
        _ollama(handler).check_available()


def test_ollama_check_available_connection_refused():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(LLMUnavailable, match="起動"):
        _ollama(handler).check_available()


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _claude(response):
    pytest.importorskip("anthropic")
    messages = _FakeMessages(response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return ClaudeLLM(ClaudeConfig(), client=client), messages


def _resp(stop_reason="end_turn", text=GOOD):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="general_harms") if stop_reason == "refusal" else None,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0),
    )


def test_claude_request_shape():
    llm, messages = _claude(_resp())
    assert llm.generate("sys", "user", MinutesDraft).title == "題名"
    k = messages.kwargs
    assert k["model"] == "claude-sonnet-5-5"
    assert k["output_config"]["effort"] == "low"
    assert k["output_config"]["format"]["type"] == "json_schema"
    assert k["fallbacks"] == "default" and k["betas"] == ["server-side-fallback-2026-07-01"]
    assert k["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in k and "temperature" not in k


def test_claude_refusal_is_error():
    llm, _ = _claude(_resp("refusal", text=""))
    with pytest.raises(LLMError, match="拒否"):
        llm.generate("s", "u", MinutesDraft)
