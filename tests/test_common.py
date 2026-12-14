"""Unit tests for configuration loading, hashing, JSON serialization, and contracts."""

import json
import math
import subprocess
from pathlib import Path

import pytest

from nba_shots.common import (
    ALLOWED_FEATURES,
    BOX_FEATURES,
    CV_FEATURES,
    DEFAULT_CONFIG,
    EXTRA_FEATURES,
    H1_LLM_FEATURES,
    SHOT_CHART_FEATURES,
    environment,
    load_config,
    sha256,
    utc_now,
    write_json,
)


def test_load_config_returns_independent_default_copy():
    cfg = load_config()
    assert cfg == DEFAULT_CONFIG
    cfg["xgboost"]["n_estimators"] = 999
    cfg["numeric_features"].append("extra")
    assert DEFAULT_CONFIG["xgboost"]["n_estimators"] == 300
    assert "extra" not in DEFAULT_CONFIG["numeric_features"]


def test_load_config_merges_partial_xgboost_and_top_level_overrides(tmp_path):
    override = tmp_path / "override.json"
    override.write_text(
        json.dumps(
            {
                "seed": 7,
                "include_player_history": True,
                "shot_families": ["jump"],
                "extra_features": ["release_height_bh"],
                "xgboost": {"max_depth": 2},
            }
        )
    )
    cfg = load_config(override)
    assert cfg["seed"] == 7
    assert cfg["include_player_history"] is True
    assert cfg["shot_families"] == ["jump"]
    assert cfg["extra_features"] == ["release_height_bh"]
    assert cfg["xgboost"]["max_depth"] == 2
    assert cfg["xgboost"]["n_estimators"] == DEFAULT_CONFIG["xgboost"]["n_estimators"]


def test_load_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_a_key": 1}))
    with pytest.raises(ValueError, match="Unknown configuration keys"):
        load_config(bad)


@pytest.mark.parametrize(
    ("train", "val"),
    [(0.0, 0.2), (1.0, 0.1), (0.7, 0.0), (0.6, 0.4), (0.7, 0.35)],
)
def test_load_config_rejects_invalid_split_fractions(tmp_path, train, val):
    bad = tmp_path / "splits.json"
    bad.write_text(json.dumps({"train_fraction": train, "validation_fraction": val}))
    with pytest.raises(ValueError, match="Split fractions"):
        load_config(bad)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"numeric_features": [], "categorical_features": []}, "nonempty and unique"),
        ({"numeric_features": ["shot_distance", "shot_distance"]}, "nonempty and unique"),
        ({"numeric_features": ["y_true"]}, "approved tabular"),
        ({"categorical_features": ["release_height_bh"]}, "approved tabular"),
    ],
)
def test_load_config_rejects_invalid_feature_lists(tmp_path, payload, match):
    bad = tmp_path / "features.json"
    bad.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=match):
        load_config(bad)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"extra_features": []}, "extra_features"),
        ({"extra_features": ["not_an_extra"]}, "extra_features"),
        ({"shot_families": []}, "shot_families"),
        ({"shot_families": ["alley_oop"]}, "shot_families"),
    ],
)
def test_load_config_rejects_invalid_extra_or_family_subsets(tmp_path, payload, match):
    bad = tmp_path / "subsets.json"
    bad.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=match):
        load_config(bad)


def test_sha256_computes_exact_digest_across_chunk_boundary(tmp_path):
    target = tmp_path / "blob.bin"
    payload = b"abc" * 400_000  # > 1 MiB to exercise multi-chunk reading
    target.write_bytes(payload)
    import hashlib

    assert sha256(target) == hashlib.sha256(payload).hexdigest()


def test_write_json_creates_parents_and_rejects_nonfinite(tmp_path):
    out = tmp_path / "nested" / "dir" / "data.json"
    write_json(out, {"a": 1, "b": [2, 3]})
    text = out.read_text()
    assert text.endswith("\n")
    assert json.loads(text) == {"a": 1, "b": [2, 3]}

    with pytest.raises(ValueError):
        write_json(tmp_path / "nan.json", {"bad": math.nan})


def test_utc_now_and_feature_allowlist_invariants():
    stamp = utc_now()
    assert stamp.endswith("+00:00")
    assert set(EXTRA_FEATURES) == {"cv", "boxes"}
    assert not (ALLOWED_FEATURES & SHOT_CHART_FEATURES)
    assert not (ALLOWED_FEATURES & BOX_FEATURES)
    assert CV_FEATURES <= ALLOWED_FEATURES
    assert BOX_FEATURES <= H1_LLM_FEATURES


def test_environment_collects_metadata_and_handles_missing_git(monkeypatch):
    meta = environment()
    assert {"python", "platform", "packages", "git_commit", "git_dirty"} <= set(meta)

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 128, stdout="", stderr="not a git repo")

    monkeypatch.setattr(subprocess, "run", fake_run)
    outside = environment()
    assert outside["git_commit"] is None
    assert outside["git_dirty"] is False
    assert isinstance(Path(str(outside["python"])), Path)
