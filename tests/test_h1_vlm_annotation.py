"""Unit tests for the answer parsing in scripts/h1_vlm_annotation.py (no API calls)."""

import pytest

from scripts import h1_vlm_annotation as vlm


@pytest.mark.parametrize(("value", "expected"), [("0", 0), ("2", 2), ("3+", 3), (4, 4)])
def test_dribble_n_parses_counts_and_open_ended_top_bucket(value, expected):
    assert vlm.dribble_n(value) == expected


@pytest.mark.parametrize("value", [None, "unclear"])
def test_dribble_n_keeps_unclear_answers_missing(value):
    assert vlm.dribble_n(value) is None


def test_load_key_reads_dotenv_before_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OTHER=1\nOPENROUTER_API_KEY='from-file'\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    assert vlm.load_key() == "from-file"


def test_load_key_falls_back_to_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OTHER=1\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    assert vlm.load_key() == "from-env"


def test_load_key_fails_loudly_without_a_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        vlm.load_key()


def test_spent_sums_ledger_costs(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "WORK", tmp_path)
    assert vlm.spent() == 0.0
    (tmp_path / "ledger.jsonl").write_text('{"cost_usd": 0.25}\n{"cost_usd": 0.5}\n')
    assert vlm.spent() == pytest.approx(0.75)
