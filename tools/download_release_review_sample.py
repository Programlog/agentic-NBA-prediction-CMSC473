"""Download selected BasketEvent review videos from Hugging Face.

Read video paths from a sample manifest and download missing MP4 files.
Check that each listed video has at least one readable frame. Requires
Hugging Face access and OpenCV (the vision extra). Downloads are not revision-pinned.

Run from the repository root to list options:
    uv run --extra vision python -m tools.download_release_review_sample --help
"""

import argparse
import csv
from pathlib import Path, PurePosixPath

import cv2
from huggingface_hub import hf_hub_download


def main() -> None:
    """Download missing manifest videos and check local readability."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    downloaded = 0
    existing = 0
    failed = []

    for index, row in enumerate(rows, start=1):
        filename = row["video_path"].replace("\\", "/")
        relative = PurePosixPath(filename)

        if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != ".mp4":
            raise ValueError(f"Unsafe video path: {filename}")

        destination = args.video_root.joinpath(*relative.parts)

        # Reuse existing files; readability is checked separately below.
        if destination.exists():
            existing += 1
            print(f"[{index}/{len(rows)}] Already exists: {filename}")
            continue

        print(f"[{index}/{len(rows)}] Downloading: {filename}")

        try:
            hf_hub_download(
                repo_id="zaywas/BasketEvent",
                repo_type="dataset",
                filename=filename,
                local_dir=str(args.video_root),
            )
            downloaded += 1
        except Exception as exc:
            failed.append((filename, str(exc)))
            print(f"  Download failed: {exc}")

    print("\n=== Download summary ===")
    print(f"Existing: {existing}")
    print(f"Downloaded: {downloaded}")
    print(f"Failed: {len(failed)}")

    # Check both previously existing and newly downloaded videos.
    readable = 0
    for row in rows:
        relative = PurePosixPath(row["video_path"].replace("\\", "/"))
        destination = args.video_root.joinpath(*relative.parts)

        if not destination.is_file():
            continue

        capture = cv2.VideoCapture(str(destination))
        try:
            if capture.isOpened():
                ok, _ = capture.read()
                if ok:
                    readable += 1
        finally:
            capture.release()

    print(f"Readable videos: {readable}/{len(rows)}")

    # Signal an incomplete sample even if some downloads succeeded.
    if failed or readable != len(rows):
        raise SystemExit("Some videos failed download/readability checks.")


if __name__ == "__main__":
    main()
