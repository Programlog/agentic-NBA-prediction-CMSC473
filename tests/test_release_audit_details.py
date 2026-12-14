"""Unit tests for scripts/release_audit_details.py."""

import json

from PIL import Image

from scripts import release_audit_details as rad


def test_details_renders_contact_sheet_and_appends_window_log(tmp_path, monkeypatch):
    audit = tmp_path / "audit"
    blind = audit / "blind"
    blind.mkdir(parents=True)
    shot = "nba:0022500001:10"
    (blind / "review_index.json").write_text(json.dumps([{"shot_id": shot}]))

    def fake_render(root, shot_id, start, stop, step):
        folder = root / "blind/frames" / shot_id.replace(":", "_")
        folder.mkdir(parents=True, exist_ok=True)
        for frame in range(start, stop + 1):
            Image.new("RGB", (100, 100), "gray").save(folder / f"frame_{frame:05d}.png")

    monkeypatch.setattr(rad, "render_frames", fake_render)

    rad.details(0, 5, 10, [10, 10, 90, 90], audit=audit)
    sheet_path = blind / "frames" / "nba_0022500001_10" / "detail_5_10.jpg"
    assert sheet_path.is_file()
    with Image.open(sheet_path) as img:
        assert img.size == (1200, 700)  # 6 frames -> 2 rows of 350 px

    log_lines = (blind / "windows.jsonl").read_text().splitlines()
    assert len(log_lines) == 1
    entry = json.loads(log_lines[0])
    assert entry["shot_id"] == shot
    assert entry["start"] == 5 and entry["stop"] == 10
