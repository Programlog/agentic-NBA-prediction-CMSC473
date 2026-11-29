"""OpenRouter client with the same interface as ``nba_shots.agents.OllamaClient``.

``run_agents`` and ``crewai_assessment`` only use ``.model``, ``.digest``, ``.seed``,
``.temperature``, ``.calls`` and ``.call(messages) -> {"p_make", "rationale"}``. Kept outside
``src/`` (as in experiment 05) so ``agents.py``, its hash and its local-only rule are unchanged.

One provider is pinned with fallbacks off, so every call goes to the same deployment. The API key
is read from ``OPENROUTER_API_KEY`` (the gitignored ``.env``) and is never logged. A per-process
cost cap stops the run before it can overspend; the key's own OpenRouter limit is a second cap.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests

from nba_shots.agents import OUTPUT_SCHEMA, parse_assessment

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
PROVIDER = "SiliconFlow"  # 100% uptime when chosen; fp8; supports JSON schema, not seeds
QUANTIZATION = "fp8"
RETRYABLE = {408, 429, 500, 502, 503, 504}


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal KEY=VALUE loader; existing environment variables win."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


class BudgetExceeded(RuntimeError):
    pass


class OpenRouterClient:
    def __init__(
        self,
        model: str = MODEL,
        provider: str = PROVIDER,
        seed: int = 42,
        num_predict: int = 512,
        max_cost_usd: float = 3.0,
        session=None,
    ):
        load_dotenv()
        self._key = os.environ.get("OPENROUTER_API_KEY")
        if not self._key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (add it to .env)")
        self.model = model
        self.provider = provider
        self.digest = f"openrouter:{model}:provider={provider}:quantization={QUANTIZATION}"
        self.seed = seed  # kept for the run_agents interface; this provider ignores seeds
        self.temperature = 0.0
        self.num_predict = num_predict
        self.max_cost_usd = max_cost_usd
        self.cost_usd = 0.0
        self.calls = []
        self.session = session or requests.Session()

    def _payload(self, messages) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.num_predict,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "assessment", "strict": True, "schema": OUTPUT_SCHEMA},
            },
            "provider": {
                "order": [self.provider],
                "allow_fallbacks": False,
                "require_parameters": True,
                "quantizations": [QUANTIZATION],
            },
            "usage": {"include": True},
        }

    def _post(self, messages) -> dict:
        """One completion; transport errors and rate limits are retried, nothing else."""
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        for attempt in range(5):
            try:
                response = self.session.post(
                    URL, json=self._payload(messages), headers=headers, timeout=(10, 180)
                )
            except requests.RequestException:
                if attempt == 4:
                    raise
            else:
                if response.status_code not in RETRYABLE:
                    if response.status_code == 402:
                        raise BudgetExceeded("OpenRouter credits or key limit exhausted")
                    response.raise_for_status()
                    return response.json()
                if attempt == 4:
                    response.raise_for_status()
            time.sleep(2 ** (attempt + 1))
        raise RuntimeError("unreachable")

    def call(self, messages):
        if self.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(f"Spent ${self.cost_usd:.4f} >= cap ${self.max_cost_usd:.2f}")
        started = time.perf_counter()
        log = {
            "messages": messages,
            "status": "error",
            "p_make": None,
            "sampling_seed": None,
            "sampling_temperature": self.temperature,
        }
        self.calls.append(log)
        try:
            payload = self._post(messages)
            if "error" in payload:
                raise RuntimeError(f"OpenRouter error: {payload['error']}")
            usage = payload.get("usage") or {}
            cost = float(usage.get("cost") or 0.0)
            self.cost_usd += cost
            raw = payload["choices"][0]["message"]["content"]
            log.update(
                {
                    "raw_response": raw,
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "cost_usd": cost,
                    "provider": payload.get("provider"),
                    "served_model": payload.get("model"),
                    "generation_id": payload.get("id"),
                }
            )
            if payload.get("provider") != self.provider:
                raise RuntimeError(f"Served by {payload.get('provider')!r}, not {self.provider}")
            assessment = parse_assessment(raw)
            log.update({"status": "ok", **assessment})
            return assessment
        except Exception as error:
            log["error"] = str(error)
            raise
        finally:
            log["runtime_seconds"] = time.perf_counter() - started
