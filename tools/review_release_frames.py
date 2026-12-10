"""Frame-by-frame viewer for manually reviewing basketball shot releases.

Opens one clip in an OpenCV window and steps through it with the keyboard, so a reviewer can find
and print the release frame. Nothing is written to disk.

Keys: D next frame, A previous, F forward 10, B back 10, P print the frame number, Q/Esc quit.

Usage (from the repository root; needs the ``vision`` extra and a display)::

    uv run python tools/review_release_frames.py path/to/clip.mp4
"""

import argparse
from pathlib import Path

import cv2

# Largest on-screen size; bigger frames are scaled down, smaller ones are never enlarged.
MAX_WIDTH, MAX_HEIGHT = 1100, 700

# Key -> frame offset. Moves are clamped to the clip by ``next_frame_index``.
FRAME_STEPS = {ord("d"): 1, ord("a"): -1, ord("f"): 10, ord("b"): -10}
QUIT_KEYS = {ord("q"), 27}  # 27 is Esc
PRINT_KEY = ord("p")


def next_frame_index(key: int, frame_index: int, frame_count: int) -> int:
    """Return the frame to show after ``key``, clamped to ``[0, frame_count - 1]``.

    Keys without a step (print, quit, anything else) keep the current frame.
    """
    step = FRAME_STEPS.get(key, 0)
    return min(max(frame_index + step, 0), frame_count - 1)


def display_scale(width: int, height: int) -> float:
    """Scale factor (at most 1.0) that fits a ``width`` x ``height`` frame on screen."""
    return min(1.0, MAX_WIDTH / width, MAX_HEIGHT / height)


def review_video(video_path: Path) -> None:
    """Show ``video_path`` interactively until the reviewer quits or a frame cannot be read.

    Raises RuntimeError if the clip cannot be opened or reports no frames.
    """
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)

    if frame_count <= 0:
        capture.release()
        raise RuntimeError("Video contains no readable frames")

    print(f"Video: {video_path}")
    print(f"Frames: {frame_count}, FPS: {fps:.2f}")
    print("Controls: D = next | A = previous | F = +10 | B = -10")
    print("          P = print frame number | Q = quit")

    frame_index = 0

    try:
        while True:
            # Seek explicitly each time so the label always matches the decoded frame.
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()

            if not success:
                print(f"Unable to read frame {frame_index}")
                break

            height, width = frame.shape[:2]
            scale = display_scale(width, height)

            if scale < 1.0:
                frame = cv2.resize(
                    frame,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

            cv2.putText(
                frame,
                f"Frame {frame_index}/{frame_count - 1}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            cv2.imshow("NBA Release Frame Review", frame)

            key = cv2.waitKey(0) & 0xFF

            if key in QUIT_KEYS:
                break
            if key == PRINT_KEY:
                print(f"Selected frame: {frame_index}")
            frame_index = next_frame_index(key, frame_index, frame_count)
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Step through a clip to find the release frame")
    parser.add_argument("video", type=Path)
    args = parser.parse_args()

    review_video(args.video)


if __name__ == "__main__":
    main()
