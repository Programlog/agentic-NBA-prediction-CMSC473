"""Experiment 08's OpenRouter client, with a fake HTTP session (no network, no cost)."""

import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "experiments/h2/08_unified_cv_comparison/openrouter_client.py"
spec = importlib.util.spec_from_file_location("openrouter_client_08", PATH)
orc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orc)

KEY = "sk-or-v1-test-key-never-logged"
MESSAGES = [{"role": "user", "content": "estimate"}]


class Response:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def ok(p=0.37, provider="SiliconFlow", cost=0.0002):
    return Response(
        200,
        {
            "id": "gen-1",
            "provider": provider,
            "model": orc.MODEL,
            "choices": [
                {"message": {"content": json.dumps({"p_make": p, "rationale": "close and open"})}}
            ],
            "usage": {"prompt_tokens": 1800, "completion_tokens": 90, "cost": cost},
        },
    )


class Session:
    def __init__(self, *responses):
        self.responses, self.sent = list(responses), []

    def post(self, url, json, headers, timeout):
        self.sent.append({"url": url, "json": json, "headers": headers})
        return self.responses.pop(0)


@pytest.fixture
def client_for(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(orc.time, "sleep", lambda _: None)
    return lambda *responses, **kw: orc.OpenRouterClient(session=Session(*responses), **kw)


def test_request_pins_one_provider_without_fallbacks_and_asks_for_the_schema(client_for):
    client = client_for(ok())
    assert client.call(MESSAGES) == {"p_make": 0.37, "rationale": "close and open"}
    sent = client.session.sent[0]["json"]
    assert sent["model"] == "qwen/qwen3-30b-a3b-instruct-2507"
    assert sent["provider"]["order"] == ["SiliconFlow"]
    assert sent["provider"]["allow_fallbacks"] is False
    assert sent["provider"]["require_parameters"] is True
    assert sent["response_format"]["json_schema"]["schema"] == orc.OUTPUT_SCHEMA
    assert sent["temperature"] == 0.0 and sent["max_tokens"] == 512
    assert "seed" not in sent  # the pinned provider does not support seeds


def test_call_log_matches_the_ollama_interface_and_never_holds_the_key(client_for):
    client = client_for(ok())
    client.call(MESSAGES)
    (log,) = client.calls
    assert log["status"] == "ok" and log["p_make"] == 0.37
    assert log["prompt_tokens"] == 1800 and log["completion_tokens"] == 90
    assert log["provider"] == "SiliconFlow" and log["runtime_seconds"] >= 0
    assert KEY not in json.dumps(log, default=str)
    assert client.digest.startswith("openrouter:qwen/qwen3-30b-a3b-instruct-2507:")


def test_rate_limits_are_retried_as_one_logical_call(client_for):
    client = client_for(Response(429, {}), Response(503, {}), ok())
    assert client.call(MESSAGES)["p_make"] == 0.37
    assert len(client.calls) == 1 and len(client.session.sent) == 3


def test_answers_from_another_provider_are_failures(client_for):
    client = client_for(ok(provider="Nebius"))
    with pytest.raises(RuntimeError, match="Nebius"):
        client.call(MESSAGES)
    assert client.calls[0]["status"] == "error" and client.calls[0]["p_make"] is None


def test_unparseable_answers_stay_visible_failures(client_for):
    bad = ok()
    bad.body["choices"][0]["message"]["content"] = "about 40 percent"
    client = client_for(bad)
    with pytest.raises(ValueError):
        client.call(MESSAGES)
    assert client.calls[0]["status"] == "error" and "raw_response" in client.calls[0]


def test_cost_cap_and_exhausted_credits_stop_the_run(client_for):
    client = client_for(ok(cost=0.6), max_cost_usd=0.5)
    client.call(MESSAGES)
    with pytest.raises(orc.BudgetExceeded):
        client.call(MESSAGES)
    with pytest.raises(orc.BudgetExceeded):
        client_for(Response(402, {})).call(MESSAGES)


def test_missing_key_is_an_error(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        orc.OpenRouterClient()
