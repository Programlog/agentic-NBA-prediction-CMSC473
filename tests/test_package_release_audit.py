"""Unit tests for scripts/package_release_audit.py."""

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from nba_shots.common import sha256
from scripts import package_release_audit as pkg


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_package_rejects_tampered_label_hash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "audit"
    (audit / "private").mkdir(parents=True)
    (audit / "blind").mkdir(parents=True)
    (audit / "unblinded").mkdir(parents=True)

    label = tmp_path / "label.json"
    label.write_text("{}")

    monkeypatch.setattr(
        pkg, "verify_freeze", lambda _: {"sample_size": 1, "seed": 42, "population": 1}
    )
    monkeypatch.setattr(pkg, "checked_references", lambda _: [{"shot_id": "s1"}])
    monkeypatch.setattr(pkg, "select_sample", lambda pool, n, seed: list(pool))

    _write_csv(
        audit / "private/pool.csv",
        [{"shot_id": "s1", "clip_path": "c.mp4"}],
        ["shot_id", "clip_path"],
    )
    _write_csv(
        audit / "private/selection.csv",
        [{"shot_id": "s1", "clip_path": "c.mp4"}],
        ["shot_id", "clip_path"],
    )
    _write_csv(
        audit / "blind/manifest.csv",
        [{"shot_id": "s1", "clip_path": "c.mp4"}],
        ["shot_id", "clip_path"],
    )
    (audit / "private/automatic.json").write_text(
        json.dumps([{"shot_id": "s1", "label_path": str(label), "label_sha256": "0" * 64}])
    )
    (audit / "unblinded/identity_reviews.json").write_text("[]")

    with pytest.raises(AssertionError):
        pkg.package(audit, tmp_path / "out")


def test_package_writes_report_evidence_and_verification_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "audit"
    out = tmp_path / "out"
    for d in ["private", "blind", "unblinded"]:
        (audit / d).mkdir(parents=True)
    (tmp_path / "data/release_audit_source").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "data/release_audit_source/pool_audit.json").write_text("{}")
    (tmp_path / "docs/release_audit.md").write_text("# Method\n")

    cases = [
        "nba:0022500020:360",
        "nba:0022500007:718",
        "nba:0022500004:319",
        "nba:0022500007:498",
        "nba:0022500022:30",
    ]
    label = tmp_path / "label.json"
    label.write_text("{}")
    label_hash = sha256(label)

    pool = [{"shot_id": sid, "clip_path": "c.mp4"} for sid in cases]
    _write_csv(audit / "private/pool.csv", pool, ["shot_id", "clip_path"])
    _write_csv(audit / "private/selection.csv", pool, ["shot_id", "clip_path"])
    _write_csv(audit / "blind/manifest.csv", pool, ["shot_id", "clip_path"])

    refs = []
    auto = []
    comparisons = []
    for sid in cases:
        ev = audit / f"{sid.replace(':', '_')}_ref.png"
        ident = audit / "unblinded" / f"{sid.replace(':', '_')}_identity.png"
        Image.new("RGB", (32, 32), "blue").save(ev)
        Image.new("RGB", (32, 32), "red").save(ident)
        refs.append({"shot_id": sid, "release_frame": 10, "evidence": [str(ev)]})
        auto.append(
            {
                "shot_id": sid,
                "release_frame": None,
                "label_path": str(label),
                "label_sha256": label_hash,
            }
        )
        comparisons.append(
            {
                "shot_id": sid,
                "timing_category": "missing",
                "signed_error": "",
                "shooter_match": "match",
                "defender_match": "match",
            }
        )

    (audit / "private/automatic.json").write_text(json.dumps(auto))
    (audit / "unblinded/identity_reviews.json").write_text("[]")
    for name in [
        "freeze.json",
        "reference_freeze.json",
        "blind/references.json",
        "blind/targets.json",
        "blind/review_protocol.json",
        "blind/alignment.json",
        "blind/windows.jsonl",
    ]:
        (audit / name).write_text("{}")

    metrics_payload = {
        "timing_counts": {"within_3": 0, "early": 0, "late": 0, "missing": 5},
        "reference_scorable": 5,
    }
    monkeypatch.setattr(
        pkg, "verify_freeze", lambda _: {"sample_size": 5, "seed": 42, "population": 5}
    )
    monkeypatch.setattr(pkg, "checked_references", lambda _: refs)
    monkeypatch.setattr(pkg, "select_sample", lambda p, n, s: list(p))
    monkeypatch.setattr(pkg, "compare_rows", lambda r, a, i: comparisons)
    monkeypatch.setattr(pkg, "summarize", lambda c: metrics_payload)

    def fake_score_audit(a, o):
        o.mkdir(parents=True, exist_ok=True)
        (o / "metrics.json").write_text(json.dumps(metrics_payload))
        _write_csv(o / "comparisons.csv", comparisons, list(comparisons[0].keys()))
        (o / "report.md").write_text("# Report\n\n## Cases for review\n")
        return {"ok": True}

    monkeypatch.setattr(pkg, "score_audit", fake_score_audit)

    result = pkg.package(audit, out)
    assert result == {"ok": True}
    ver = json.loads((out / "verification.json").read_text())
    assert ver["sampled"] == 5
    assert ver["frozen_clip_and_label_hashes_match"] is True
    assert (out / "evidence" / "nba_0022500020_360_timing.jpg").exists()
