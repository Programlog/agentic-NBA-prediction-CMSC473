"""Strict, resumable calls for the two matched vision conditions."""

import base64
import fcntl
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

MODEL = "gpt-6-luna"
REASONING_EFFORT = "none"
LIMIT = 5_000_000  # microdollars
REJECTED_STATUSES = (400, 401, 403, 404, 429)
RESERVE = 2_000  # Covers the fixed sheet, bounded prompt and up to 160 output tokens.
SCHEMA = {
    "setup": ("catch_and_shoot", "pull_up", "other", "unknown"),
    "lateral_movement": ("yes", "no", "unknown"),
    "balance": ("stable", "off_balance", "unknown"),
    "closes_lane": ("yes", "no", "unknown"),
    "hand_near_release": ("yes", "no", "unknown"),
}
SETUP = tuple(SCHEMA)[:3]
CONTEST = tuple(SCHEMA)[3:]
PROMPT = (
    "Eight frames in chronological order, left to right, top to bottom, through release. "
    "Tag only visible evidence. Use unknown when obscured. Setup describes whether the "
    "shooter catches then shoots without a dribble, pulls up after a dribble, or visibly "
    "uses a different setup. Lateral movement is across the court just before release. "
    "Balance describes body control at release. A closing defender moves into the "
    "shooter's lane. A near hand reaches the ball or shooting hand at release. "
    "Do not identify players, predict the result, or use external information."
)


class BudgetStop(RuntimeError):
    pass


def response_schema(fields):
    return {
        "type": "object",
        "properties": {key: {"type": "string", "enum": list(SCHEMA[key])} for key in fields},
        "required": list(fields),
        "additionalProperties": False,
    }


def validate(tags, fields):
    if (
        not isinstance(tags, dict)
        or set(tags) != set(fields)
        or any(tags[key] not in SCHEMA[key] for key in fields)
    ):
        raise ValueError("Invalid tags")
    return tags


def _save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, sort_keys=True))
    temporary.replace(path)


def conditions(call):
    multi = call("setup specialist", SETUP) | call("contest specialist", CONTEST)
    initial = call("single analyst initial", tuple(SCHEMA))
    single = call("single analyst revision", tuple(SCHEMA), initial)
    return {"multi": multi, "single": single}


class VisionClient:
    def __init__(self, cache, api):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.api = api

    def status(self):
        records = [json.loads(path.read_text()) for path in self.cache.glob("*.json")]
        return {
            "calls": len(records),
            "statuses": dict(Counter(row["status"] for row in records)),
            "response_models": dict(
                Counter(row["response_model"] for row in records if row.get("response_model"))
            ),
            "charged_or_reserved_usd": sum(row["charge"] for row in records) / 1_000_000,
            "latency_seconds": sum(row.get("seconds", 0) for row in records),
        }

    def call(self, image, role, fields, prior=None):
        instruction = f"{PROMPT} Role: {role}."
        if prior is not None:
            instruction += (
                f" Reassess and revise this first pass: {json.dumps(prior, sort_keys=True)}"
            )
        schema = response_schema(fields)
        spec = json.dumps(
            [MODEL, REASONING_EFFORT, instruction, schema, 160, "high"], sort_keys=True
        )
        key = hashlib.sha256(image + spec.encode()).hexdigest()
        path = self.cache / f"{key}.json"
        unknown = {field: "unknown" for field in fields}
        with (self.cache / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                record = json.loads(path.read_text())
                if record.get("http_status") not in REJECTED_STATUSES and record["status"] not in (
                    "BadRequestError",
                    "AuthenticationError",
                    "PermissionDeniedError",
                    "NotFoundError",
                    "RateLimitError",
                ):
                    return validate(record.get("tags", unknown), fields)
                path.replace(self.cache / f"{key}-rejected-{time.time_ns()}.json")
            if round(self.status()["charged_or_reserved_usd"] * 1_000_000) + RESERVE > LIMIT:
                raise BudgetStop("Shared $5 OpenAI cap reached")
            _save(path, {"status": "pending", "charge": RESERVE})
            start = time.monotonic()
            try:
                response = self.api.chat.completions.create(
                    model=MODEL,
                    reasoning_effort=REASONING_EFFORT,
                    temperature=0,
                    max_completion_tokens=160,
                    store=False,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": instruction},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64,"
                                        + base64.b64encode(image).decode(),
                                        "detail": "high",
                                    },
                                },
                            ],
                        }
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "shot_tags",
                            "strict": True,
                            "schema": schema,
                        },
                    },
                )
            except Exception as error:
                _save(
                    path,
                    {
                        "status": type(error).__name__,
                        "charge": RESERVE,
                        "seconds": time.monotonic() - start,
                        "http_status": getattr(error, "status_code", None),
                    },
                )
                if getattr(error, "status_code", None) in REJECTED_STATUSES:
                    raise BudgetStop(
                        f"OpenAI request stopped with HTTP {error.status_code}"
                    ) from None
                return unknown
            usage = response.usage
            charge = request_charge(usage) if usage else RESERVE
            try:
                tags = validate(json.loads(response.choices[0].message.content), fields)
                status = "ok"
            except (TypeError, ValueError, IndexError, AttributeError):
                tags, status = unknown, "invalid_response"
            _save(
                path,
                {
                    "status": status,
                    "charge": charge,
                    "tags": tags,
                    "response_model": getattr(response, "model", None),
                    "seconds": time.monotonic() - start,
                },
            )
            if charge > RESERVE:
                raise BudgetStop("Observed cost exceeded the per-call reservation")
            return tags


def request_charge(usage):
    # Use the $0.125/M cache-write input rate for every input token as an upper
    # bound and $0.50/M for output, then round up to whole microdollars.
    return (usage.prompt_tokens + 4 * usage.completion_tokens + 7) // 8
