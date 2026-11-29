"""The frozen H2 (Kaggle) prompts, specialist layout and call counts must not change.

`tests/fixtures/h2_default_prompts.json` holds the exact messages the agent conditions sent on
`main` (commit f39b549) for three Kaggle-style shots. Opt-in features such as the four-agent
box layout must leave every one of them byte-identical.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("crewai")

from tests.fixtures.make_h2_default_prompts import record  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "h2_default_prompts.json"


def test_default_kaggle_prompts_layout_and_calls_are_unchanged():
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(record(), sort_keys=True, ensure_ascii=False))
    assert current["prompt_version"] == expected["prompt_version"]
    assert current["conditions"] == expected["conditions"]
    for now, then in zip(current["shots"], expected["shots"], strict=True):
        assert now["features"] == then["features"]
        assert now["specialists"] == then["specialists"]
        for condition, record_then in then["conditions"].items():
            record_now = now["conditions"][condition]
            assert record_now["call_budget"] == record_then["call_budget"], condition
            assert len(record_now["messages"]) == len(record_then["messages"]), condition
            for sent_now, sent_then in zip(record_now["messages"], record_then["messages"]):
                assert sent_now == sent_then, condition
    assert current == expected
