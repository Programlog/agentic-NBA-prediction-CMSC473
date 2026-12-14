"""Download the selected BasketEvent review videos from Hugging Face and check they decode.

Reads the manifest written by ``tools/select_release_review_sample.py`` (a ``video_path`` column
of dataset-relative ``.mp4`` paths), downloads every clip not already under ``--video-root``, then
confirms each one opens and yields a first frame. Exits non-zero if any clip failed.

Usage (from the repository root; needs the ``vision`` extra and network access)::

    uv run python tools/download_release_review_sample.py \\
        --manifest reports/review_sample.csv --video-root data/basketevent/videos
"""

import argparse
import csv
from collections.abc import Callable
from pathlib import Path, PurePosixPath

DATASET_REPO = "zaywas/BasketEvent"


def safe_relative_path(video_path: str) -> PurePosixPath:
    """Return ``video_path`` as a relative POSIX path, rejecting anything that could escape.

    Windows separators are normalized. Raises ValueError for absolute paths, ``..`` parts or a
    non-``.mp4`` suffix, so a manifest cannot write outside the video root.
    """
    filename = video_path.replace("\\", "/")
    relative = PurePosixPath(filename)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != ".mp4":
        raise ValueError(f"Unsafe video path: {filename}")
    return relative


def local_path(video_root: Path, relative: PurePosixPath) -> Path:
    """Where a dataset-relative clip lives under ``video_root``."""
    return video_root.joinpath(*relative.parts)


def download_missing(
    rows: list[dict], video_root: Path, download: Callable[[str], object]
) -> tuple[int, int, list[tuple[str, str]]]:
    """Download every manifest clip that is not already on disk.

    Args:
        rows: Manifest rows with a ``video_path`` column.
        video_root: Local folder that mirrors the dataset layout.
        download: Called with the dataset-relative filename; any exception counts as a failure.

    Returns:
        ``(existing, downloaded, failed)``, where ``failed`` lists ``(filename, error)`` pairs.
        Every path is validated before anything is downloaded.
    """
    paths = [safe_relative_path(row["video_path"]) for row in rows]
    existing, downloaded, failed = 0, 0, []
    for index, relative in enumerate(paths, start=1):
        filename = relative.as_posix()
        if local_path(video_root, relative).exists():
            existing += 1
            print(f"[{index}/{len(rows)}] Already exists: {filename}")
            continue
        print(f"[{index}/{len(rows)}] Downloading: {filename}")
        try:
            download(filename)
            downloaded += 1
        except Exception as exc:  # keep going; failures are reported and fail the run
            failed.append((filename, str(exc)))
            print(f"  Download failed: {exc}")
    return existing, downloaded, failed


def is_readable(path: Path) -> bool:
    """True if ``path`` is a file OpenCV can open and decode a first frame from."""
    import cv2

    if not path.is_file():
        return False
    capture = cv2.VideoCapture(str(path))
    try:
        return bool(capture.isOpened() and capture.read()[0])
    finally:
        capture.release()


def count_readable(rows: list[dict], video_root: Path, readable=is_readable) -> int:
    """Number of manifest clips under ``video_root`` that pass ``readable``."""
    return sum(
        readable(local_path(video_root, safe_relative_path(row["video_path"]))) for row in rows
    )


def hugging_face_downloader(video_root: Path) -> Callable[[str], object]:
    """Return a function that downloads one BasketEvent file into ``video_root``."""
    from huggingface_hub import hf_hub_download

    def download(filename: str):
        """Download a single BasketEvent clip file into ``video_root``."""
        return hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=filename,
            local_dir=str(video_root),
        )

    return download


def main() -> None:
    """Command-line entry point; exits with an error if any clip is missing or unreadable."""
    parser = argparse.ArgumentParser(description="Download and check BasketEvent review videos")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    existing, downloaded, failed = download_missing(
        rows, args.video_root, hugging_face_downloader(args.video_root)
    )

    print("\n=== Download summary ===")
    print(f"Existing: {existing}")
    print(f"Downloaded: {downloaded}")
    print(f"Failed: {len(failed)}")

    readable = count_readable(rows, args.video_root)
    print(f"Readable videos: {readable}/{len(rows)}")

    # Signal an incomplete sample even if some downloads succeeded.
    if failed or readable != len(rows):
        raise SystemExit("Some videos failed download/readability checks.")


if __name__ == "__main__":
    main()
