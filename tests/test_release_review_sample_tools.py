"""Unit tests for the release-review sampling, download and frame-viewer tools.

Covers tools/select_release_review_sample.py, tools/download_release_review_sample.py and the
pure helpers of tools/review_release_frames.py. No network, display or real dataset is used.
"""

import csv
from pathlib import Path, PurePosixPath

import pytest

pytest.importorskip("cv2")

from tools import download_release_review_sample as download_tool  # noqa: E402
from tools import review_release_frames as viewer  # noqa: E402
from tools import select_release_review_sample as select_tool  # noqa: E402

# ---------------------------------------------------------------------------------------------
# select_release_review_sample
# ---------------------------------------------------------------------------------------------


def write_report(path: Path, counts: dict[str, int]) -> Path:
    """Write a diagnostics CSV with ``counts[status]`` JSON clips per status."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["clip_path", "status", "selected_release_frame"])
        writer.writeheader()
        for status, count in counts.items():
            for i in range(count):
                writer.writerow(
                    {
                        "clip_path": f"game/{status}_{i:02}.json",
                        "status": status,
                        "selected_release_frame": str(i),
                    }
                )
        # A non-JSON row must never be sampled.
        writer.writerow(
            {
                "clip_path": "game/other.txt",
                "status": "release_not_found",
                "selected_release_frame": "",
            }
        )
    return path


ENOUGH = {name: target + 3 for name, target in select_tool.CATEGORIES.items()}


def test_select_sample_takes_target_per_category(tmp_path):
    report = write_report(tmp_path / "report.csv", ENOUGH)
    sample = select_tool.select_sample(report, tmp_path / "videos")
    counts = {name: 0 for name in select_tool.CATEGORIES}
    for row in sample:
        counts[row["diagnostic_status"]] += 1
    assert counts == select_tool.CATEGORIES
    assert all(row["clip_path"].endswith(".json") for row in sample)
    assert all(row["video_path"].endswith(".mp4") for row in sample)


def test_select_sample_is_reproducible_for_a_seed(tmp_path):
    report = write_report(tmp_path / "report.csv", ENOUGH)
    first = select_tool.select_sample(report, tmp_path, seed=1)
    assert first == select_tool.select_sample(report, tmp_path, seed=1)


def test_select_sample_prefers_local_videos(tmp_path):
    report = write_report(tmp_path / "report.csv", ENOUGH)
    local = tmp_path / "videos" / "game" / "release_not_found_05.mp4"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"")
    sample = select_tool.select_sample(report, tmp_path / "videos")
    chosen = [row for row in sample if row["local_video_available"]]
    assert [row["video_path"] for row in chosen] == ["game/release_not_found_05.mp4"]


def test_select_sample_rejects_too_few_clips(tmp_path):
    report = write_report(tmp_path / "report.csv", {**ENOUGH, "release_not_found": 1})
    with pytest.raises(ValueError, match="release_not_found: need"):
        select_tool.select_sample(report, tmp_path)


# ---------------------------------------------------------------------------------------------
# download_release_review_sample
# ---------------------------------------------------------------------------------------------


def test_safe_relative_path_normalizes_windows_separators():
    assert download_tool.safe_relative_path("game\\clip.mp4") == PurePosixPath("game/clip.mp4")


@pytest.mark.parametrize("bad", ["/abs/clip.mp4", "../clip.mp4", "game/../../x.mp4", "a.json"])
def test_safe_relative_path_rejects_escapes_and_non_mp4(bad):
    with pytest.raises(ValueError, match="Unsafe video path"):
        download_tool.safe_relative_path(bad)


def test_download_missing_skips_existing_and_records_failures(tmp_path):
    (tmp_path / "game").mkdir()
    (tmp_path / "game" / "have.mp4").write_bytes(b"x")
    rows = [{"video_path": f"game/{name}.mp4"} for name in ["have", "get", "broken"]]
    requested = []

    def fake_download(filename):
        requested.append(filename)
        if "broken" in filename:
            raise OSError("404")

    existing, downloaded, failed = download_tool.download_missing(rows, tmp_path, fake_download)
    assert (existing, downloaded) == (1, 1)
    assert failed == [("game/broken.mp4", "404")]
    assert requested == ["game/get.mp4", "game/broken.mp4"]


def test_download_missing_validates_every_path_before_downloading(tmp_path):
    rows = [{"video_path": "game/ok.mp4"}, {"video_path": "../escape.mp4"}]
    requested = []
    with pytest.raises(ValueError):
        download_tool.download_missing(rows, tmp_path, requested.append)
    assert requested == []


def test_count_readable_uses_checker_on_local_paths(tmp_path):
    rows = [{"video_path": "a/x.mp4"}, {"video_path": "a/y.mp4"}]
    seen = []
    count = download_tool.count_readable(
        rows, tmp_path, readable=lambda path: seen.append(path) or path.name == "x.mp4"
    )
    assert count == 1
    assert seen == [tmp_path / "a" / "x.mp4", tmp_path / "a" / "y.mp4"]


def test_is_readable_is_false_for_missing_or_corrupt_files(tmp_path):
    assert not download_tool.is_readable(tmp_path / "missing.mp4")
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    assert not download_tool.is_readable(corrupt)


# ---------------------------------------------------------------------------------------------
# review_release_frames
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "start", "expected"),
    [("d", 5, 6), ("a", 5, 4), ("f", 5, 15), ("b", 15, 5), ("p", 5, 5), ("x", 5, 5)],
)
def test_next_frame_index_steps(key, start, expected):
    assert viewer.next_frame_index(ord(key), start, 100) == expected


def test_next_frame_index_clamps_to_clip():
    assert viewer.next_frame_index(ord("b"), 3, 100) == 0
    assert viewer.next_frame_index(ord("f"), 95, 100) == 99


def test_display_scale_never_enlarges_and_fits_screen():
    assert viewer.display_scale(640, 360) == 1.0
    assert viewer.display_scale(2200, 700) == pytest.approx(0.5)
    assert viewer.display_scale(1100, 1400) == pytest.approx(0.5)


def test_review_video_rejects_unopenable_clip(tmp_path):
    with pytest.raises(RuntimeError, match="Could not open video"):
        viewer.review_video(tmp_path / "missing.mp4")
