"""BARD pose extraction for docs/h1_bard_pose.md (stage 2). Runs on a Colab GPU; reads no outcome.

    python scripts/h1_bard_pose_colab.py --order reports/h1_bard_pose/order.csv \
        --out /content/drive/MyDrive/bard_pose --scratch /content/scratch

Self-contained (numpy, pandas, opencv, ultralytics, huggingface_hub). For each shot of the frozen
ordered list, in order: download the clip from the pinned Hugging Face revision, find the release,
compute the features, write one small JSON per shot to <out>/shots/, delete the video.

- Resumable: a shot whose JSON exists is skipped; shots are always processed in list order, so
  the processed set is a prefix of the list.
- Time budget (pre-registered, 5.5 h): total processing time = sum of per-shot times stored in the
  shot files + model loading per session (<out>/sessions.jsonl). Time spent waiting on network
  retries is excluded. Before each shot the total is recomputed from Drive; at >= budget the run
  stops. A shot that ends past the budget is stored with in_budget = false and is not in the
  cohort. Work lost to a disconnect mid-shot is not counted (that shot restarts).
- Frames: decoded forward only as far as needed. Pass 1 (yolo11s, ball only, 2x2 tiles
  upscaled 2x, 10 fps) locates a candidate; pass 2 (yolo11m-pose + yolo11m ball, 1280 px,
  30 fps) scans from candidate - 1.0 s and stops at the first confirmed release r, which needs
  at most 2 frames (30 fps) after r.
  Features use frame r only. No later frame is ever decoded once the release is confirmed.
- Network errors: wait and retry the same clip; never recorded as a data failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTP; Xet gave 401s in the pose round

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HF_REPO = "GabrieleGiudici/BARD"
HF_REVISION = "d98a075d42c46518cf5b3c7255cb4c6d207adeef"
PLACEHOLDER_MD5, PLACEHOLDER_BYTES = "ba77f14c62", 869_898
BUDGET_HOURS = 5.5

FAST_WEIGHTS, FAST_FPS = "yolo11s.pt", 10
TILE_SCALE, TILE_OVERLAP = 2, 64  # pass 1: 2x2 tiles (64 px overlap), each upscaled 2x
PASS1_BALL_CONF = 0.20
RISE_WIDTHS, JUMP_WIDTHS = 1.0, 4.0  # pass 1: ball rises >= 1 width, moves <= 4 widths
POSE_WEIGHTS, BALL_WEIGHTS, IMGSZ, FINE_FPS = "yolo11m-pose.pt", "yolo11m.pt", 1280, 30
PERSON, BALL = 0, 32
BALL_CONF, PERSON_CONF = 0.10, 0.25
MIN_CONF = 0.5  # keypoint confidence (pose round)
SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE = (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)
LOOKAHEAD = 2  # frames at 30 fps
HOLD_FRAMES = 3  # ball held within the previous 3 frames (each pass at its own rate)
BACK_S, AHEAD_S = 1.0, 0.5  # pass-2 window around a pass-1 candidate
MAX_CANDIDATES = 6
MIN_HEIGHT_RATIO = 0.5  # other people shorter than half the shooter's box are not on the play
TEAM_LAB_DIST = 40.0  # torso colour distance (OpenCV 8-bit Lab) above which a person is a defender
NEAR_TORSO, HAND_TORSO = 1.0, 2.0
POSE = [
    "pose_elbow_angle",
    "pose_wrist_above_shoulder",
    "pose_elbow_above_shoulder",
    "pose_release_height",
    "pose_knee_angle",
]
DEFENCE = ["def_nearest_torso", "def_within_1_torso", "def_hand_above_shoulder"]
FEATURES = POSE + DEFENCE


# ---------------------------------------------------------------- geometry


def _point(kp: np.ndarray, i: int):
    return kp[i, :2] if kp[i, 2] >= MIN_CONF else None


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def torso_length(kp: np.ndarray) -> float:
    """Euclidean distance in pixels between mean visible shoulders and mean visible hips."""
    shoulders = [p for p in (_point(kp, i) for i in SHOULDER) if p is not None]
    hips = [p for p in (_point(kp, i) for i in HIP) if p is not None]
    if not shoulders or not hips:
        return np.nan
    torso = float(np.linalg.norm(np.mean(shoulders, axis=0) - np.mean(hips, axis=0)))
    return torso if torso >= 1 else np.nan


def pose_features(keypoints) -> dict:
    """The pose round's five features (scripts/h1_pose_round.py), unchanged."""
    values = {name: np.nan for name in POSE}
    if keypoints is None:
        return values
    kp = np.asarray(keypoints, dtype=float)
    torso = torso_length(kp)
    sides = [s for s in (0, 1) if _point(kp, WRIST[s]) is not None]
    if sides:
        s = min(sides, key=lambda k: kp[WRIST[k], 1])
        shoulder, elbow, wrist = _point(kp, SHOULDER[s]), _point(kp, ELBOW[s]), kp[WRIST[s], :2]
        if shoulder is not None and elbow is not None:
            values["pose_elbow_angle"] = _angle(shoulder, elbow, wrist)
        if shoulder is not None:
            values["pose_wrist_above_shoulder"] = (shoulder[1] - wrist[1]) / torso
            if elbow is not None:
                values["pose_elbow_above_shoulder"] = (shoulder[1] - elbow[1]) / torso
        ankles = [p for p in (_point(kp, i) for i in ANKLE) if p is not None]
        if ankles:
            values["pose_release_height"] = (np.mean(ankles, axis=0)[1] - wrist[1]) / torso
    knees = []
    for side in (0, 1):
        hip, knee, ankle = (_point(kp, j[side]) for j in (HIP, KNEE, ANKLE))
        if hip is not None and knee is not None and ankle is not None:
            knees.append(_angle(hip, knee, ankle))
    if knees:
        values["pose_knee_angle"] = float(np.mean(knees))
    return {k: float(v) for k, v in values.items()}


def anchor(person: dict) -> np.ndarray:
    """Hip midpoint when a hip is visible, else the box centre."""
    kp = np.asarray(person["kp"], dtype=float)
    hips = [p for p in (_point(kp, i) for i in HIP) if p is not None]
    if hips:
        return np.mean(hips, axis=0)
    x1, y1, x2, y2 = person["box"]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


def defence_features(shooter: dict, others: list[dict]) -> dict:
    """Defenders = other people at least half the shooter's box height whose torso colour differs
    from the shooter's by more than TEAM_LAB_DIST. Distances in shooter torso lengths."""
    values = {name: np.nan for name in DEFENCE}
    kp = np.asarray(shooter["kp"], dtype=float)
    torso = torso_length(kp)
    if not torso >= 1 or shooter.get("lab") is None:
        return values
    height = shooter["box"][3] - shooter["box"][1]
    defenders = [
        o
        for o in others
        if o["box"][3] - o["box"][1] >= MIN_HEIGHT_RATIO * height
        and o.get("lab") is not None
        and float(np.linalg.norm(np.subtract(o["lab"], shooter["lab"]))) > TEAM_LAB_DIST
    ]
    base = anchor(shooter)
    dist = [float(np.linalg.norm(anchor(o) - base)) / torso for o in defenders]
    values["def_nearest_torso"] = min(dist) if dist else np.nan
    values["def_within_1_torso"] = float(sum(d <= NEAR_TORSO for d in dist))
    shoulders = [p for p in (_point(kp, i) for i in SHOULDER) if p is not None]
    if shoulders:
        top = min(p[1] for p in shoulders)
        flag = 0.0
        for o, d in zip(defenders, dist):
            okp = np.asarray(o["kp"], dtype=float)
            wrists = [p for p in (_point(okp, i) for i in WRIST) if p is not None]
            if d <= HAND_TORSO and any(w[1] < top for w in wrists):
                flag = 1.0
        values["def_hand_above_shoulder"] = flag
    return values


def features(raw: dict) -> dict:
    """All eight features from a shot file's stored release-frame detections."""
    if raw.get("shooter") is None:
        return {name: np.nan for name in FEATURES}
    return {
        **pose_features(raw["shooter"]["kp"]),
        **defence_features(raw["shooter"], raw.get("others", [])),
    }


def torso_lab(frame: np.ndarray, person: dict):
    """Median Lab colour of the torso (shoulder-hip box, else the box's upper middle)."""
    import cv2

    kp = np.asarray(person["kp"], dtype=float)
    pts = [p for p in (_point(kp, i) for i in SHOULDER + HIP) if p is not None]
    x1, y1, x2, y2 = person["box"]
    if len(pts) >= 3:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        a, b, c, d = min(xs), min(ys), max(xs), max(ys)
        w, h = c - a, d - b
        a, c, b, d = a + 0.2 * w, c - 0.2 * w, b + 0.1 * h, d - 0.1 * h
    else:
        w, h = x2 - x1, y2 - y1
        a, c, b, d = x1 + 0.3 * w, x2 - 0.3 * w, y1 + 0.2 * h, y1 + 0.5 * h
    a, b = max(0, int(a)), max(0, int(b))
    c, d = min(frame.shape[1], int(c) + 1), min(frame.shape[0], int(d) + 1)
    if c - a < 2 or d - b < 2:
        return None
    lab = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return [float(v) for v in np.median(lab, axis=0)]


# ---------------------------------------------------------------- release rule (NSVA + section 18)


def _centre_width(ball):
    x1, y1, x2, y2 = ball[:4]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2]), max(x2 - x1, y2 - y1)


def _wrist_dists(person, ball) -> list[float]:
    centre, _ = _centre_width(ball)
    kp = np.asarray(person["kp"], dtype=float)
    return [float(np.linalg.norm(centre - w)) for i in WRIST if (w := _point(kp, i)) is not None]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _match(people, box):
    scores = [_iou(p["box"], box) for p in people]
    return int(np.argmax(scores)) if scores and max(scores) >= 0.3 else None


def holder(det: dict):
    """Person with a wrist within one ball width of the ball centre (nearest such), if any."""
    ball = det["ball"]
    if ball is None:
        return None
    _, width = _centre_width(ball)
    best, best_d = None, np.inf
    for i, person in enumerate(det["people"]):
        d = _wrist_dists(person, ball)
        if d and min(d) < best_d:
            best, best_d = i, min(d)
    return best if best_d <= width else None


def separated(person, ball) -> bool:
    """Section 18: ball centre more than one ball width from both (visible) wrists."""
    d = _wrist_dists(person, ball)
    _, width = _centre_width(ball)
    return len(d) > 0 and min(d) > width


def above_shoulder(person, ball) -> bool:
    """True when the ball centre lies above the person's highest visible shoulder."""
    centre, _ = _centre_width(ball)
    kp = np.asarray(person["kp"], dtype=float)
    shoulders = [p for p in (_point(kp, i) for i in SHOULDER) if p is not None]
    return bool(shoulders) and centre[1] < min(s[1] for s in shoulders)


class ReleaseScan:
    """The NSVA script's online, first-occurrence release detector (frames fed in order).

    Candidate f: the last holder held the ball within the previous 3 frames, and at f the ball
    centre is above their shoulders and more than one ball width from both wrists. Confirmed when
    each of the next LOOKAHEAD frames (where ball and holder are found) keeps the ball separated
    and not lower than at f. The first confirmed candidate is the release.
    """

    def __init__(self):
        self.dets: list[dict] = []
        self.hold: tuple[int, list] | None = None
        self.pending: list[tuple[int, list]] = []
        self.release: tuple[int, list] | None = None

    def feed(self, det: dict) -> bool:
        """Advance the release scan by one frame; return True once a candidate is confirmed."""
        f = len(self.dets)
        self.dets.append(det)
        survivors = []
        for cand in self.pending:
            if not self._confirm(cand, f):
                continue
            if f - cand[0] >= LOOKAHEAD:
                self.release = cand
                return True
            survivors.append(cand)
        self.pending = survivors
        ball = det["ball"]
        h = holder(det)
        if h is not None:
            self.hold = (f, det["people"][h]["box"])
            return False
        if ball is None or self.hold is None or f - self.hold[0] > HOLD_FRAMES:
            return False
        i = _match(det["people"], self.hold[1])
        if i is None:
            return False
        person = det["people"][i]
        if separated(person, ball) and above_shoulder(person, ball):
            self.pending.append((f, person["box"]))
        return False

    def _confirm(self, cand, f) -> bool:
        if f == cand[0]:
            return True
        det, base = self.dets[f], self.dets[cand[0]]
        if det["ball"] is None:
            return True
        i = _match(det["people"], cand[1])
        if i is None:
            return True
        centre, _ = _centre_width(det["ball"])
        base_centre, _ = _centre_width(base["ball"])
        return separated(det["people"][i], det["ball"]) and centre[1] <= base_centre[1] + 2


class CoarseScan:
    """Pass 1 locator on the tiled ball detections only (10 fps, no person boxes): a candidate
    is a coarse frame where the ball, also seen in the previous coarse frame, is at least one
    ball width higher than there and has moved at most four ball widths (the same object)."""

    def __init__(self):
        self.prev = None

    def feed(self, ball) -> bool:
        """Return True when ``ball`` rises at least ``RISE_WIDTHS`` widths from the prior frame."""
        prev, self.prev = self.prev, ball
        if ball is None or prev is None:
            return False
        (x0, y0), w0 = _centre_width(prev)
        (x1, y1), _ = _centre_width(ball)
        moved = float(np.hypot(x1 - x0, y1 - y0))
        return y0 - y1 >= RISE_WIDTHS * w0 and moved <= JUMP_WIDTHS * w0


# ---------------------------------------------------------------- models and frames


class Models:
    """Bundle YOLO ball-coarse, pose, and ball-fine detectors on a target device."""

    def __init__(self, device):
        from ultralytics import YOLO

        self.device = device
        self.fast = YOLO(FAST_WEIGHTS)
        self.pose = YOLO(POSE_WEIGHTS)
        self.ball = YOLO(BALL_WEIGHTS)

    def coarse(self, frame):
        """Most confident ball over 2x2 overlapping tiles, each upscaled TILE_SCALE times."""
        import cv2

        h, w = frame.shape[:2]
        tw, th = w // 2 + TILE_OVERLAP, h // 2 + TILE_OVERLAP
        origins = [(x, y) for y in (0, h - th) for x in (0, w - tw)]
        tiles = [
            cv2.resize(
                frame[y : y + th, x : x + tw],
                (tw * TILE_SCALE, th * TILE_SCALE),
                interpolation=cv2.INTER_LINEAR,
            )
            for x, y in origins
        ]
        size = int(np.ceil(tw * TILE_SCALE / 32) * 32)
        results = self.fast.predict(
            tiles,
            imgsz=size,
            conf=PASS1_BALL_CONF,
            classes=[BALL],
            verbose=False,
            device=self.device,
        )
        best = None
        for (x, y), r in zip(origins, results):
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if best is None or c > best[4]:
                    b = b / TILE_SCALE
                    best = [b[0] + x, b[1] + y, b[2] + x, b[3] + y, float(c)]
        return [float(v) for v in best] if best else None

    def fine(self, frame) -> dict:
        """Run full-frame pose and ball detection; return people boxes/keypoints and best ball."""
        p = self.pose.predict(
            frame, imgsz=IMGSZ, conf=PERSON_CONF, verbose=False, device=self.device
        )[0]
        d = self.ball.predict(
            frame, imgsz=IMGSZ, conf=BALL_CONF, classes=[BALL], verbose=False, device=self.device
        )[0]
        people = []
        if p.keypoints is not None and len(p.boxes):
            for box, kp in zip(p.boxes.xyxy.cpu().numpy(), p.keypoints.data.cpu().numpy()):
                people.append({"box": box.round(1).tolist(), "kp": kp.round(2).tolist()})
        ball = None
        if len(d.boxes):
            conf = d.boxes.conf.cpu().numpy()
            i = int(np.argmax(conf))
            ball = [*map(float, d.boxes.xyxy.cpu().numpy()[i]), float(conf[i])]
        return {"people": people, "ball": ball}


class Frames:
    """Forward-only decoder that keeps the 30 fps grid frames of the last ~1.6 s in memory."""

    def __init__(self, path: Path):
        import cv2

        self.cap = cv2.VideoCapture(str(path))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fine_step = max(1, round(self.fps / FINE_FPS))
        self.coarse_step = self.fine_step * max(1, round(FINE_FPS / FAST_FPS))
        self.cache: dict[int, np.ndarray] = {}
        self.next = 0  # next source frame to decode
        self.ended = False

    def get(self, i: int):
        """Decode forward until frame ``i`` and return it from the rolling 1.6 s cache."""
        while self.next <= i and not self.ended:
            ok, frame = self.cap.read()
            if not ok:
                self.ended = True
                break
            if self.next % self.fine_step == 0:
                self.cache[self.next] = frame
            self.next += 1
        keep = self.next - int(1.6 * self.fps)
        for k in [k for k in self.cache if k < keep]:
            del self.cache[k]
        return self.cache.get(i)

    def close(self):
        """Release the underlying OpenCV video capture."""
        self.cap.release()


# ---------------------------------------------------------------- one shot


def find_release(frames: Frames, models: Models) -> dict:
    """Pass 1 candidates in order; for each, pass 2 from candidate - 1.0 s, at most to
    candidate + 0.5 s, stopping at the first confirmed release."""
    coarse, tried, f = CoarseScan(), [], 0
    fine_frames = coarse_frames = coarse_balls = 0
    while len(tried) < MAX_CANDIDATES:
        frame = frames.get(f)
        if frame is None:
            break
        ball = models.coarse(frame)
        coarse_frames += 1
        coarse_balls += ball is not None
        if not coarse.feed(ball):
            f += frames.coarse_step
            continue
        c = f
        tried.append(c)
        start = max(0, c - int(round(BACK_S * frames.fps)))
        start -= start % frames.fine_step
        stop = c + int(round(AHEAD_S * frames.fps))
        scan, idx = ReleaseScan(), []
        g = start
        while g <= stop + LOOKAHEAD * frames.fine_step:
            img = frames.get(g)
            if img is None:
                break
            det = models.fine(img)
            idx.append(g)
            fine_frames += 1
            if scan.feed(det):
                k, box = scan.release
                r = idx[k]
                det_r = scan.dets[k]
                i = _match(det_r["people"], box)
                frame_r = frames.get(r)  # still cached: r is within the last 1.6 s
                people = det_r["people"]
                for p in people:
                    p["lab"] = torso_lab(frame_r, p)
                shooter = people[i] if i is not None else None
                others = [p for j, p in enumerate(people) if j != i]
                return {
                    "status": "ok" if shooter is not None else "release_no_shooter",
                    "release_frame": r,
                    "release_s": r / frames.fps,
                    "pass1_candidate_frame": c,
                    "candidates_tried": len(tried),
                    "coarse_frames": coarse_frames,
                    "coarse_ball_frames": coarse_balls,
                    "fine_frames": fine_frames,
                    "last_frame_decoded": frames.next - 1,
                    "shooter": shooter,
                    "others": others,
                    "ball": det_r["ball"],
                }
            if g > stop and not scan.pending:
                break
            g += frames.fine_step
        coarse = CoarseScan()  # resume pass 1 after the window
        f = max(f + frames.coarse_step, stop + frames.coarse_step)
        f -= f % frames.coarse_step
    return {
        "status": "no_candidate" if not tried else "no_release",
        "candidates_tried": len(tried),
        "coarse_frames": coarse_frames,
        "coarse_ball_frames": coarse_balls,
        "fine_frames": fine_frames,
        "last_frame_decoded": frames.next - 1,
    }


STRIP_HALF = 9  # validation strips: frames r-9 .. r+9 at 30 fps
VALIDATION_GAME = "0062400001"  # NBA Cup final: the only BARD game outside the cohort


def write_strip(path: Path, rec: dict, out: Path) -> None:
    """Validation only (Cup final clips): crops around the shooter for frames r-9..r+9 at 30 fps,
    labelled with the offset from the detected release, plus the full frame at r."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    step = max(1, round(rec["fps"] / FINE_FPS))
    r = rec["release_frame"]
    want = {r + k * step: k for k in range(-STRIP_HALF, STRIP_HALF + 1)}
    frames, i = {}, 0
    while i <= max(want):
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            frames[want[i]] = frame
        i += 1
    cap.release()
    x1, y1, x2, y2 = rec["shooter"]["box"]
    h = (y2 - y1) * 3.0
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - 0.4 * (y2 - y1)
    full = frames[0].copy()
    H, W = full.shape[:2]
    a, b = int(max(0, cx - h / 2)), int(max(0, cy - h / 2))
    c, d = int(min(W, cx + h / 2)), int(min(H, cy + h / 2))
    tiles = []
    for k in range(-STRIP_HALF, STRIP_HALF + 1):
        if k not in frames:
            tiles.append(np.zeros((320, 320, 3), np.uint8))
            continue
        img = frames[k].copy()
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
        if k == 0 and rec.get("ball"):
            bx1, by1, bx2, by2 = map(int, rec["ball"][:4])
            cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 0, 255), 1)
        crop = cv2.resize(img[b:d, a:c], (320, 320))
        cv2.putText(crop, f"{k:+d}", (8, 34), 0, 1.1, (255, 255, 255), 3)
        cv2.putText(crop, f"{k:+d}", (8, 34), 0, 1.1, (0, 0, 0), 1)
        tiles.append(crop)
    tiles.append(np.zeros((320, 320, 3), np.uint8))
    rows = [np.hstack(tiles[j : j + 5]) for j in range(0, 20, 5)]
    cv2.rectangle(full, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
    full = cv2.resize(full, (1600, int(1600 * H / W)))
    cv2.imwrite(str(out), np.vstack([full, *rows]))


def download(clip_id: str, scratch: Path) -> tuple[Path, float]:
    """Returns the path and the seconds spent in network retries (excluded from the budget)."""
    from huggingface_hub import hf_hub_download

    waited = 0.0
    for attempt in range(30):
        t0 = time.perf_counter()
        try:
            path = hf_hub_download(
                HF_REPO, clip_id, repo_type="dataset", revision=HF_REVISION, local_dir=scratch
            )
            return Path(path), waited
        except Exception as error:  # network: retry the same clip, never a data failure
            print("network retry", clip_id, attempt, type(error).__name__, error, flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
            waited += time.perf_counter() - t0
    raise RuntimeError(f"network retries exhausted for {clip_id}; rerun to resume")


def process(row, models: Models, scratch: Path, strips: Path | None = None) -> dict:
    """Download one clip, run release detection (and optional validation strip), and clean up."""
    t0 = time.perf_counter()
    path, waited = download(row.clip_id, scratch)
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    rec = {"bytes": len(data), "md5": md5}
    del data
    try:
        if md5.startswith(PLACEHOLDER_MD5) or rec["bytes"] == PLACEHOLDER_BYTES:
            rec["status"] = "placeholder"
        else:
            frames = Frames(path)
            rec.update(fps=frames.fps, n_frames=frames.n_frames)
            rec["clip_s"] = frames.n_frames / frames.fps if frames.fps else None
            if frames.get(0) is None:
                rec["status"] = "decode_failed"
            else:
                rec.update(find_release(frames, models))
            frames.close()
            if strips is not None and rec.get("status") == "ok":
                name = f"{row.seq:02d}_{row.shot_id.replace(':', '_')}.jpg"
                write_strip(path, rec, strips / name)
    finally:
        path.unlink(missing_ok=True)
    rec["t_network_wait_s"] = waited
    rec["t_s"] = time.perf_counter() - t0 - waited
    return rec


# ---------------------------------------------------------------- budget and main loop


def spent(out: Path) -> float:
    """Return total GPU/CPU compute seconds already logged under ``out``."""
    shots = sum(json.loads(p.read_text())["t_s"] for p in (out / "shots").glob("*.json"))
    sessions = out / "sessions.jsonl"
    load = 0.0
    if sessions.exists():
        load = sum(json.loads(s)["t_load_s"] for s in sessions.read_text().splitlines() if s)
    return shots + load


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temporary file rename."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def main() -> None:
    """CLI entry point for budgeted, resumable BARD pose release extraction."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default="/content/scratch")
    ap.add_argument("--limit", type=int, default=None, help="stop after N new shots (testing)")
    ap.add_argument("--budget-hours", type=float, default=BUDGET_HOURS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--strips", default=None, help="validation only: write frame strips here")
    args = ap.parse_args()

    out, scratch = Path(args.out), Path(args.scratch)
    (out / "shots").mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    order = pd.read_csv(args.order).sort_values("seq")
    if set(order.columns) & {"SHOT_MADE_FLAG", "EVENT_TYPE", "y_true", "result"}:
        raise RuntimeError("the shot list carries an outcome column")
    strips = None
    if args.strips:
        if not order.game_id.astype(str).str.zfill(10).eq(VALIDATION_GAME).all():
            raise RuntimeError(
                "strips (which show post-release frames) are for Cup final clips only"
            )
        strips = Path(args.strips)
        strips.mkdir(parents=True, exist_ok=True)
    budget = args.budget_hours * 3600
    if spent(out) >= budget:
        print(f"budget used up ({spent(out) / 3600:.2f} h); nothing to do")
        return

    import torch

    device = args.device or (0 if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    models = Models(device)
    session = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "t_load_s": time.perf_counter() - t0,
    }
    with open(out / "sessions.jsonl", "a") as stream:
        stream.write(json.dumps(session) + "\n")

    done, total = 0, spent(out)  # recomputed from Drive once per session, then accumulated
    existing = {p.name for p in (out / "shots").glob("*.json")}
    for row in order.itertuples():
        name = f"{row.seq:05d}_{row.shot_id.replace(':', '_')}.json"
        target = out / "shots" / name
        if name in existing:
            continue
        if total >= budget:
            print(f"budget reached: {total / 3600:.3f} h; stopping before seq {row.seq}")
            break
        if args.limit is not None and done >= args.limit:
            break
        rec = {"seq": int(row.seq), "shot_id": row.shot_id, "clip_id": row.clip_id}
        rec.update(process(row, models, scratch, strips))
        rec["in_budget"] = bool(total + rec["t_s"] <= budget)
        rec["features"] = features(rec) if rec.get("status") == "ok" else None
        write_atomic(target, json.dumps(rec, default=float).replace("NaN", "null"))
        done += 1
        total += rec["t_s"]
        print(
            f"seq {row.seq} {rec['status']} {rec['t_s']:.1f}s total {total / 3600:.3f}h", flush=True
        )
        if not rec["in_budget"]:
            print("budget reached during this shot; it is outside the cohort. Stopping.")
            break
    shutil.rmtree(scratch / ".cache", ignore_errors=True)


if __name__ == "__main__":
    main()
