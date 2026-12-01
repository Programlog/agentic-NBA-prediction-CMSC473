"""Prepare blind review images and bounded, cropped inference sheets."""

from pathlib import Path

import cv2
import numpy as np
import requests
from cohort import sha256

REVISION = "d98a075d42c46518cf5b3c7255cb4c6d207adeef"
SOURCE = f"https://huggingface.co/datasets/GabrieleGiudici/BARD/resolve/{REVISION}"


def acquire(video, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial")
    try:
        with requests.get(f"{SOURCE}/{video}", stream=True, timeout=(10, 45)) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def read_frames(path, indices):
    """Decode sequentially, ending at the largest requested index."""
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError("Video could not be opened")
        requested = set(indices)
        frames = {}
        for index in range(max(requested) + 1):
            success, frame = video.read()
            if not success:
                raise ValueError(f"Could not decode frame {index}")
            if index in requested:
                frames[index] = frame
        return [frames[index] for index in indices]
    finally:
        video.release()


def frame_metadata(path):
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not video.isOpened() or not np.isfinite(fps) or fps <= 0 or count < 1:
            raise ValueError("Invalid clip metadata")
        return fps, count
    finally:
        video.release()


def review_sheet(path, start, stop, step):
    """Render a local reviewer contact sheet over an explicit inclusive window."""
    _, count = frame_metadata(path)
    if not 0 <= start <= stop < count or step < 1 or (stop - start) // step >= 64:
        raise ValueError("Invalid review window")
    indices = list(range(start, stop + 1, step))
    cells = []
    for index, frame in zip(indices, read_frames(path, indices), strict=True):
        cell = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        cv2.putText(cell, str(index), (5, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cells.append(cell)
    cells.extend(np.zeros_like(cells[0]) for _ in range(-len(cells) % 4))
    return np.vstack([np.hstack(cells[start : start + 4]) for start in range(0, len(cells), 4)])


def rectangle(coords, width, height):
    if len(coords) != 4 or any(type(value) is not int for value in coords):
        raise ValueError("Rectangles require four integer coordinates")
    left, top, right, bottom = coords
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Rectangle falls outside image")
    return left, top, right, bottom


def inference_sheet(path, review):
    if review["status"] != "verified" or sha256(path) != review["clip_sha256"]:
        raise ValueError("The clip needs a verified, hash-matched release")
    fps, count = frame_metadata(path)
    release = review["release_frame"]
    if type(release) is not int or not 0 <= release < count:
        raise ValueError("Invalid release frame")
    indices = np.rint(np.linspace(max(0, release - fps), release, 8)).astype(int).tolist()
    if len(set(indices)) != 8:
        raise ValueError("Too few frames before release")
    crops = []
    for frame in read_frames(path, indices):
        height, width = frame.shape[:2]
        for overlay in review["overlay_boxes"]:
            left, top, right, bottom = rectangle(overlay, width, height)
            frame[top:bottom, left:right] = 0
        left, top, right, bottom = rectangle(review["crop"], width, height)
        crop = frame[top:bottom, left:right]
        scale = min(256 / crop.shape[1], 144 / crop.shape[0])
        tile = cv2.resize(
            crop,
            (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        cell = np.zeros((144, 256, 3), dtype=np.uint8)
        dy, dx = (144 - tile.shape[0]) // 2, (256 - tile.shape[1]) // 2
        cell[dy : dy + tile.shape[0], dx : dx + tile.shape[1]] = tile
        crops.append(cell)
    ok, encoded = cv2.imencode(".png", np.vstack([np.hstack(crops[:4]), np.hstack(crops[4:])]))
    if not ok:
        raise ValueError("Could not encode inference sheet")
    return encoded.tobytes(), indices


def local_clip(work, shot_id):
    return Path(work) / "clips" / (shot_id.replace(":", "_") + ".mp4")
