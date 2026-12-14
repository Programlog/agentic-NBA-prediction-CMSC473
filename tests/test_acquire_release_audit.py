"""Unit tests for scripts/acquire_release_audit.py."""

import json

import pytest

from scripts import acquire_release_audit as ara


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_download_reuses_existing_and_writes_valid_json_atomically(tmp_path, monkeypatch):
    existing = tmp_path / "already.json"
    existing.write_text('{"cached": true}')

    def fail_if_called(*args, **kwargs):
        raise AssertionError("urlopen should not be called when file exists")

    monkeypatch.setattr(ara, "urlopen", fail_if_called)
    assert ara.download("https://example.com/a.json", existing) is True

    target = tmp_path / "sub" / "fresh.json"
    monkeypatch.setattr(ara, "urlopen", lambda *a, **kw: _FakeResponse(b'{"ok": 1}'))
    assert ara.download("https://example.com/b.json", target) is True
    assert json.loads(target.read_text()) == {"ok": 1}
    assert not target.with_suffix(".json.part").exists()


def test_download_returns_false_and_leaves_no_partial_file_on_bad_json(tmp_path, monkeypatch):
    monkeypatch.setattr(ara.time, "sleep", lambda _: None)
    monkeypatch.setattr(ara, "urlopen", lambda *a, **kw: _FakeResponse(b"<html>not json</html>"))
    target = tmp_path / "bad.json"
    assert ara.download("https://example.com/bad.json", target) is False
    assert not target.exists()
    assert not target.with_suffix(".json.part").exists()


def test_main_rejects_mismatched_cached_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(ara, "ROOT", tmp_path)
    (tmp_path / "dataset_info.json").write_text(
        json.dumps({"sha": "wrong-revision", "siblings": []})
    )
    with pytest.raises(ValueError, match="pinned source revision"):
        ara.main()
