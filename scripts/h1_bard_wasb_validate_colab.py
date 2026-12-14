"""WASB ball-detector release validation for docs/h1_bard_pose.md ("WASB validation").

    python scripts/h1_bard_wasb_validate_colab.py run \
        --clips reports/h1_bard_pose/wasb_validation_clips.csv \
        --wasb-src /content/WASB-SBDT/src --wasb-weights /content/wasb_basketball_best.pth.tar \
        --out /content/drive/MyDrive/bard_wasb_val --scratch /content/scratch
    python scripts/h1_bard_wasb_validate_colab.py score <filled marking CSV>

Reads no outcome. The release pipeline is scripts/h1_bard_pose_colab.py's, unchanged (pass 1
rising-ball locator at 10 fps, pass 2 at 30 fps from candidate - 1.0 s to candidate + 0.5 s,
NSVA/section-18 wrist rule, first confirmed release, 2 frames lookahead, yolo11m-pose at 1280
px), except that the ball in BOTH passes comes from WASB (nttcom/WASB-SBDT, basketball weights)
instead of YOLO:

- WASB input: 3 consecutive frames of the 30 fps grid, whole frame warped to 512x288 (the repo's
  affine: centre, scale = max(w, h)), RGB, ImageNet normalisation, concatenated on channels.
  Non-overlapping triplets (repo default step = 3), computed in order from the clip start.
- Per frame: sigmoid heatmap, threshold 0.5, connected components, position = heatmap-weighted
  centre, score = heatmap sum (repo defaults), then the repo's online tracker (candidates within
  300 px of the previous visible position; highest score).
- WASB gives a point, not a box. The rule's "ball width" is fixed at BALL_PX_720 = 12 px at 720
  px frame height (the stage 1 measurement in the plan), scaled by frame height.
- A triplet's heatmaps use its 3 frames, so the ball at frame g can use frames up to g + 2
  (30 fps); with the 2-frame lookahead, no frame later than release + 4 (30 fps) is decoded by
  the release search. Features still use frame r only.

Guards: `run` refuses any shot or clip in the cohort (eligible shots of link_table.csv) and the
25 clips of the earlier validation; `--smoke` allows only seq 0-8 of that earlier list (already
processed; smoke test only, never validation). Strips show frames r-5 .. r+5 at 30 fps and never
decode a later frame.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_bard_pose_colab as base  # noqa: E402

WASB_COMMIT = "923462cacdeb3353b84ddebdedb3f4b7a8553b0f"
WASB_WEIGHTS_SHA256 = "8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948"
WASB_WEIGHTS_GDRIVE = "1nfECuSyJvPUmz3njZCdFERSQQbERt8FU"  # MODEL_ZOO.md, WASB / Basketball
INP_W, INP_H = 512, 288  # configs/model/wasb.yaml
FRAMES_IN = 3
HM_THRESHOLD = 0.5  # configs/detector/tracknetv2.yaml postprocessor.score_threshold
MAX_DISP = 300.0  # configs/tracker/online.yaml
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
BALL_PX_720 = 12.0  # ball width used by the release rule, at 720 px frame height
STRIP_HALF = 5  # strips: r-5 .. r+5 at 30 fps; never later
REPORTS = Path(__file__).resolve().parent.parent / "reports" / "h1_bard_pose"


# ---------------------------------------------------------------- WASB wrapper


class _AttrDict(dict):
    """The repo's HRNet reads its config both as cfg['x'] and cfg.x (omegaconf in the repo)."""

    __getattr__ = dict.__getitem__


def _attr(value):
    if isinstance(value, dict):
        return _AttrDict({k: _attr(v) for k, v in value.items()})
    return [_attr(v) for v in value] if isinstance(value, list) else value


class Wasb:
    """WASB-SBDT HRNet (basketball weights) with the repo's eval post-processing and tracker."""

    def __init__(self, src: Path, weights: Path, device):
        import torch
        import yaml

        digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
        if digest != WASB_WEIGHTS_SHA256:
            raise RuntimeError(f"WASB weights hash {digest} != pinned {WASB_WEIGHTS_SHA256}")
        cfg = _attr(yaml.safe_load((Path(src) / "configs/model/wasb.yaml").read_text()))
        assert (cfg["inp_width"], cfg["inp_height"], cfg["frames_in"]) == (INP_W, INP_H, 3)
        spec = importlib.util.spec_from_file_location("wasb_hrnet", Path(src) / "models/hrnet.py")
        hrnet = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hrnet)
        state = torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"]
        self.torch = torch
        self.device = "cuda:0" if device in (0, "0", "cuda") else device
        self.net = hrnet.HRNet(cfg)
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()

    @staticmethod
    def affine(w: int, h: int) -> np.ndarray:
        """The repo's get_transform (centre, scale = max(w, h), no rotation) as a 2x3 matrix."""
        k = INP_W / max(w, h)
        return np.array([[k, 0, INP_W / 2 - k * w / 2], [0, k, INP_H / 2 - k * h / 2]])

    def heatmaps(self, frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """3 BGR frames -> 3 sigmoid heatmaps (288x512) and the matrix mapping them back."""
        import cv2

        h, w = frames[0].shape[:2]
        trans = self.affine(w, h)
        chans = []
        for f in frames:
            img = cv2.warpAffine(f, trans, (INP_W, INP_H), flags=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            chans.append(((rgb - MEAN) / STD).transpose(2, 0, 1))
        x = self.torch.from_numpy(np.concatenate(chans, 0)[None].astype(np.float32))
        with self.torch.no_grad():
            hm = self.net(x.to(self.device))[0].sigmoid()[0].cpu().numpy()
        return hm, cv2.invertAffineTransform(trans)

    @staticmethod
    def blobs(hm: np.ndarray, inv: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Repo post-processing (concomp, use_hm_weight): (xy in frame pixels, score) per blob."""
        import cv2

        out = []
        if hm.max() <= HM_THRESHOLD:
            return out
        _, binary = cv2.threshold(hm, HM_THRESHOLD, 1, cv2.THRESH_BINARY)
        n, labels = cv2.connectedComponents(binary.astype(np.uint8))
        for m in range(1, n):
            ys, xs = np.where(labels == m)
            ws = hm[ys, xs]
            xy = np.array([np.sum(xs * ws) / ws.sum(), np.sum(ys * ws) / ws.sum()])
            out.append((inv @ np.array([xy[0], xy[1], 1.0]), float(ws.sum())))
        return out


class BallTrack:
    """WASB ball per fine (30 fps) frame, computed in non-overlapping triplets from the clip
    start, in order, with the repo's online tracker. Ball boxes have the rule's fixed width."""

    def __init__(self, frames: base.Frames, wasb: Wasb):
        self.frames, self.wasb = frames, wasb
        self.balls: dict[int, list | None] = {}  # fine index -> [x1, y1, x2, y2, score]
        self.done = 0  # fine frames processed (multiple of 3)
        self.prev = None  # last visible xy, or None if the previous frame had no ball
        self.width = None
        self.max_fine = -1  # highest fine index decoded for WASB

    def ball(self, src_frame: int):
        """Ball at a source frame on the fine grid (computes triplets up to it, in order)."""
        step = self.frames.fine_step
        i = src_frame // step
        while self.done <= i:
            idx = [self.done + k for k in range(FRAMES_IN)]
            imgs = [self.frames.get(j * step) for j in idx]
            self.max_fine = max([self.max_fine, *(j for j, m in zip(idx, imgs) if m is not None)])
            if any(m is None for m in imgs):  # clip end: no full triplet, no detection
                for j in idx:
                    self.balls.setdefault(j, None)
                    self._track([])
                self.done += FRAMES_IN
                continue
            if self.width is None:
                self.width = BALL_PX_720 * imgs[0].shape[0] / 720.0
            hms, inv = self.wasb.heatmaps(imgs)
            for j, hm in zip(idx, hms):
                xy = self._track(self.wasb.blobs(hm, inv))
                self.balls[j] = None if xy is None else self._box(*xy)
            self.done += FRAMES_IN
        return self.balls.get(i)

    def _track(self, dets):
        """Repo OnlineTracker.update: drop candidates >= MAX_DISP from the previous visible
        position (only if the previous frame had one), then take the highest score."""
        if self.prev is not None:
            dets = [d for d in dets if np.linalg.norm(d[0] - self.prev[:2]) < MAX_DISP]
        if not dets:
            self.prev = None
            return None
        xy, score = max(dets, key=lambda d: d[1])
        self.prev = np.array([xy[0], xy[1], score])
        return self.prev

    def _box(self, x, y, score):
        r = self.width / 2
        return [float(x - r), float(y - r), float(x + r), float(y + r), float(score)]

    def found_rate(self) -> float | None:
        """Share of queried fine frames where WASB produced a ball detection."""
        vals = list(self.balls.values())
        return float(np.mean([b is not None for b in vals])) if vals else None


# ---------------------------------------------------------------- release search (WASB balls)


class Pose:
    """YOLO pose detector wrapper for pass-2 player boxes and COCO keypoints."""

    def __init__(self, device):
        from ultralytics import YOLO

        self.device = device
        self.pose = YOLO(base.POSE_WEIGHTS)

    def people(self, frame) -> list[dict]:
        """Detect people in ``frame`` and return rounded boxes and keypoints."""
        p = self.pose.predict(
            frame, imgsz=base.IMGSZ, conf=base.PERSON_CONF, verbose=False, device=self.device
        )[0]
        out = []
        if p.keypoints is not None and len(p.boxes):
            for box, kp in zip(p.boxes.xyxy.cpu().numpy(), p.keypoints.data.cpu().numpy()):
                out.append({"box": box.round(1).tolist(), "kp": kp.round(2).tolist()})
        return out


def find_release(frames: base.Frames, track: BallTrack, pose: Pose) -> dict:
    """base.find_release with the WASB ball in both passes; otherwise line for line the same."""
    coarse, tried, f = base.CoarseScan(), [], 0
    fine_frames = coarse_frames = coarse_balls = 0

    def info():
        """Return diagnostic counts and WASB ball-rate stats for the clip."""
        return {
            "candidates_tried": len(tried),
            "coarse_frames": coarse_frames,
            "coarse_ball_frames": coarse_balls,
            "fine_frames": fine_frames,
            "last_frame_decoded": frames.next - 1,
            "wasb_frames": len(track.balls),
            "wasb_ball_rate": track.found_rate(),
        }

    while len(tried) < base.MAX_CANDIDATES:
        if frames.get(f) is None:
            break
        ball = track.ball(f)
        coarse_frames += 1
        coarse_balls += ball is not None
        if not coarse.feed(ball):
            f += frames.coarse_step
            continue
        c = f
        tried.append(c)
        start = max(0, c - int(round(base.BACK_S * frames.fps)))
        start -= start % frames.fine_step
        stop = c + int(round(base.AHEAD_S * frames.fps))
        scan, idx = base.ReleaseScan(), []
        g = start
        while g <= stop + base.LOOKAHEAD * frames.fine_step:
            ball = track.ball(g)  # computes WASB up to g's triplet first (order kept)
            img = frames.get(g)
            if img is None:
                break
            det = {"people": pose.people(img), "ball": ball}
            idx.append(g)
            fine_frames += 1
            if scan.feed(det):
                k, box = scan.release
                r = idx[k]
                det_r = scan.dets[k]
                i = base._match(det_r["people"], box)
                frame_r = frames.get(r)
                people = det_r["people"]
                for p in people:
                    p["lab"] = base.torso_lab(frame_r, p)
                shooter = people[i] if i is not None else None
                return {
                    "status": "ok" if shooter is not None else "release_no_shooter",
                    "release_frame": r,
                    "release_s": r / frames.fps,
                    "pass1_candidate_frame": c,
                    **info(),
                    "shooter": shooter,
                    "hold_box": list(box),
                    "others": [p for j, p in enumerate(people) if j != i],
                    "ball": det_r["ball"],
                }
            if g > stop and not scan.pending:
                break
            g += frames.fine_step
        coarse = base.CoarseScan()
        f = max(f + frames.coarse_step, stop + frames.coarse_step)
        f -= f % frames.coarse_step
    return {"status": "no_candidate" if not tried else "no_release", **info()}


# ---------------------------------------------------------------- strips


def write_strip(path: Path, rec: dict, out: Path, caption: str = "") -> None:
    """Full frame at r (shooter boxed) + shooter-area crops for r-5 .. r+5 at 30 fps, each
    labelled with its 30 fps frame number. No frame after r+5 is decoded."""
    import cv2

    step = max(1, round(rec["fps"] / base.FINE_FPS))
    r = rec["release_frame"]
    want = {r + k * step: k for k in range(-STRIP_HALF, STRIP_HALF + 1)}
    last = max(want)
    assert last == r + STRIP_HALF * step
    cap = cv2.VideoCapture(str(path))
    frames, i = {}, 0
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            frames[want[i]] = frame
        i += 1
    cap.release()
    box = (rec.get("shooter") or {}).get("box") or rec["hold_box"]
    x1, y1, x2, y2 = box
    full = frames[0].copy()
    H, W = full.shape[:2]
    side = max(2.0 * (y2 - y1), 160.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - 0.4 * (y2 - y1)
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    r30, tile = r // step, 480
    tiles = []
    for k in range(-STRIP_HALF, STRIP_HALF + 1):
        if k not in frames:
            tiles.append(np.zeros((tile, tile, 3), np.uint8))
            continue
        img = frames[k].copy()
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        crop = cv2.resize(img[b:d, a:c], (tile, tile), interpolation=cv2.INTER_CUBIC)
        label = f"{r30 + k}" + (" (detected)" if k == 0 else "")
        cv2.putText(crop, label, (8, 34), 0, 1.0, (255, 255, 255), 4)
        cv2.putText(crop, label, (8, 34), 0, 1.0, (0, 0, 0), 2)
        tiles.append(crop)
    while len(tiles) % 4:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    rows = [np.hstack(tiles[j : j + 4]) for j in range(0, len(tiles), 4)]
    cv2.rectangle(full, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
    cv2.rectangle(full, (a, b), (c, d), (255, 255, 0), 2)
    full = cv2.resize(full, (4 * tile, int(4 * tile * H / W)))
    cv2.putText(full, f"frame {r30} (30 fps), detected release", (12, 40), 0, 1.1, (0, 0, 0), 5)
    cv2.putText(
        full, f"frame {r30} (30 fps), detected release", (12, 40), 0, 1.1, (255, 255, 255), 2
    )
    if caption:
        cv2.putText(full, caption, (12, 84), 0, 1.1, (0, 0, 0), 5)
        cv2.putText(full, caption, (12, 84), 0, 1.1, (255, 255, 255), 2)
    cv2.imwrite(str(out), np.vstack([full, *rows]))


# ---------------------------------------------------------------- run


def check_list(clips: pd.DataFrame, smoke: bool) -> None:
    """Hard guards: never a cohort shot or clip; the earlier 25 only as a smoke test (seq 0-8)."""
    if set(clips.columns) & {"SHOT_MADE_FLAG", "EVENT_TYPE", "y_true", "result"}:
        raise RuntimeError("the clip list carries an outcome column")
    table = pd.read_csv(REPORTS / "link_table.csv")
    eligible = table.loc[table.clip_id.notna() & table.covers_earlier_fga.eq(False)]
    if clips.shot_id.isin(eligible.shot_id).any() or clips.clip_id.isin(eligible.clip_id).any():
        raise RuntimeError("the list contains a cohort shot or clip")
    previous = pd.read_csv(REPORTS / "validation_clips.csv")
    used = clips.clip_id.isin(previous.clip_id) | clips.shot_id.isin(previous.shot_id)
    if smoke:
        allowed = set(previous.loc[previous.seq.le(8), "clip_id"])
        if not clips.clip_id.isin(allowed).all():
            raise RuntimeError("--smoke allows only the 9 already-processed Cup final clips")
    elif used.any():
        raise RuntimeError("the earlier 25 Cup final validation clips may not be used here")


def caption(row) -> str:
    """Strip caption naming the validation target (first FGA in the clip)."""
    if not hasattr(row, "target_shooter"):
        return ""
    return (
        f"TARGET: {row.target_shooter} ({row.target_team}), Q{row.target_period} {row.target_clock}"
    )


def process(row, wasb: Wasb, pose: Pose, scratch: Path, strips: Path) -> dict:
    """Download one validation clip, run WASB + pose release search, and write its strip."""
    t0 = time.perf_counter()
    path, waited = base.download(row.clip_id, scratch)
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    rec = {"bytes": len(data), "md5": md5}
    del data
    try:
        if md5.startswith(base.PLACEHOLDER_MD5) or rec["bytes"] == base.PLACEHOLDER_BYTES:
            rec["status"] = "placeholder"
        else:
            frames = base.Frames(path)
            rec.update(fps=frames.fps, n_frames=frames.n_frames)
            if frames.get(0) is None:
                rec["status"] = "decode_failed"
            else:
                rec["frame_hw"] = list(frames.get(0).shape[:2])
                track = BallTrack(frames, wasb)
                rec.update(find_release(frames, track, pose))
                rec["wasb_last_fine_frame"] = track.max_fine
                if rec.get("release_frame") is not None:
                    # stage 3 sensitivity flag: did the search decode past release + 2 (30 fps)?
                    r30 = rec["release_frame"] // frames.fine_step
                    rec["search_past_r2"] = bool(
                        track.max_fine > r30 + base.LOOKAHEAD
                        or rec["last_frame_decoded"]
                        > rec["release_frame"] + base.LOOKAHEAD * frames.fine_step
                    )
            frames.close()
            if rec.get("release_frame") is not None:
                step = max(1, round(rec["fps"] / base.FINE_FPS))
                rec["release_frame_30fps"] = rec["release_frame"] // step
                name = f"{row.seq:02d}_{row.shot_id.replace(':', '_')}.png"
                write_strip(path, rec, strips / name, caption(row))
                rec["strip"] = name
    finally:
        path.unlink(missing_ok=True)
    rec["t_network_wait_s"] = waited
    rec["t_s"] = time.perf_counter() - t0 - waited
    return rec


def run(args) -> None:
    """Run the WASB validation pass on the registered clip list and write marking_template.csv."""
    clips = pd.read_csv(args.clips).sort_values("seq")
    if args.seqs:
        clips = clips.loc[clips.seq.isin([int(s) for s in args.seqs.split(",")])]
    check_list(clips, args.smoke)
    if args.targets:
        targets = pd.read_csv(args.targets)
        clips = clips.merge(targets, on=["seq", "shot_id"], how="left", validate="one_to_one")
        if clips.target_shot_id.isna().any():
            raise RuntimeError("every validation clip needs a target (first FGA in the clip)")
    elif not args.smoke:
        raise RuntimeError("--targets is required for the validation run")
    out, scratch = Path(args.out), Path(args.scratch)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "strips").mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)

    import torch

    device = args.device or (0 if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    wasb = Wasb(Path(args.wasb_src), Path(args.wasb_weights), device)
    pose = Pose(device)
    session = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "t_load_s": time.perf_counter() - t0,
        "wasb_commit": WASB_COMMIT,
        "wasb_weights_sha256": WASB_WEIGHTS_SHA256,
    }
    with open(out / "sessions.jsonl", "a") as stream:
        stream.write(json.dumps(session) + "\n")

    for row in clips.itertuples():
        target = out / "clips" / f"{row.seq:02d}_{row.shot_id.replace(':', '_')}.json"
        if target.exists():
            continue
        rec = {"seq": int(row.seq), "shot_id": row.shot_id, "clip_id": row.clip_id}
        rec.update(process(row, wasb, pose, scratch, out / "strips"))
        base.write_atomic(target, json.dumps(rec, default=float).replace("NaN", "null"))
        print(
            f"seq {row.seq} {rec['status']} ball rate {rec.get('wasb_ball_rate')} "
            f"release {rec.get('release_frame_30fps')} {rec['t_s']:.1f}s",
            flush=True,
        )
    write_template(clips, out)


TARGET_COLS = [
    "target_shooter",
    "target_team",
    "target_period",
    "target_clock",
    "target_shot_id",
    "target_action_type",
]


def write_template(clips: pd.DataFrame, out: Path) -> None:
    """Build ``marking_template.csv`` from saved per-clip JSON records under ``out``."""
    rows = []
    for row in clips.itertuples():
        p = out / "clips" / f"{row.seq:02d}_{row.shot_id.replace(':', '_')}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        found = rec.get("release_frame") is not None
        rows.append(
            {
                "clip_id": row.clip_id,
                "release_found": "yes" if found else "no",
                "my_release_frame": "",
                "shooter_correct": "",
                "notes": "",
                **{k: getattr(row, k, "") for k in TARGET_COLS},
                "seq": row.seq,
                "listed_shot_id": row.shot_id,
                "status": rec["status"],
                "detected_release_frame_30fps": rec.get("release_frame_30fps", ""),
                "strip": rec.get("strip", ""),
                "wasb_ball_rate": rec.get("wasb_ball_rate"),
                "search_past_r2": rec.get("search_past_r2", ""),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "marking_template.csv", index=False)
    print(f"{len(table)} clips; release found on {(table.release_found == 'yes').sum()}")
    print("marking template:", out / "marking_template.csv")


# ---------------------------------------------------------------- score (stage V3)

FOUND_MIN, FRAME_TOL, TIMING_MIN, SHOOTER_MIN = 20, 3, 0.70, 0.85  # pre-registered


JUMP_RULE = "Jump Shot|Fadeaway|Pullup|Step Back"  # the NSVA ACTION_TYPE rule (case-sensitive)


def _criteria(m: pd.DataFrame) -> dict:
    """Counts and shares for the three criteria on a set of marked clips."""
    found = m.loc[m.release_found.str.strip().str.lower().eq("yes")]
    marks = found.my_release_frame.str.strip().str.lower()
    shooter = found.shooter_correct.str.strip().str.lower()
    if marks.eq("").any() or (~shooter.isin(["yes", "no"])).any():
        raise RuntimeError("every clip with a release needs my_release_frame and shooter_correct")
    numeric = pd.to_numeric(marks, errors="coerce")
    bad = numeric.isna() & ~marks.eq("not in strip")
    if bad.any():
        raise RuntimeError(f"unreadable marks: {marks[bad].tolist()}")
    detected = pd.to_numeric(found.detected_release_frame_30fps)
    within = (numeric - detected).abs().le(FRAME_TOL) & numeric.notna()
    n = len(found)
    return {
        "clips": len(m),
        "release_found": f"{n} of {len(m)}",
        "release_found_share": n / len(m) if len(m) else None,
        "within_3_frames": f"{int(within.sum())} of {n}",
        "within_3_share": float(within.mean()) if n else None,
        "shooter_correct": f"{int(shooter.eq('yes').sum())} of {n}",
        "shooter_share": float(shooter.eq("yes").mean()) if n else None,
    }


def score(path: str) -> dict:
    """The three pre-registered criteria on all 25 clips (the decision). 'not in strip' counts as
    more than 3 frames off. Descriptive secondary (owner, 2026-12-03, before the run): the same
    three criteria for jump-shot and non-jump targets separately; no pass/fail there."""
    m = pd.read_csv(path, dtype=str).fillna("")
    if len(m) != 25:
        raise RuntimeError(f"expected 25 clips, got {len(m)}")
    res = _criteria(m)
    n = int(res["release_found"].split()[0])
    res["c1_pass"] = n >= FOUND_MIN
    res["c2_pass"] = bool(n and res["within_3_share"] >= TIMING_MIN)
    res["c3_pass"] = bool(n and res["shooter_share"] >= SHOOTER_MIN)
    res["all_pass"] = res["c1_pass"] and res["c2_pass"] and res["c3_pass"]
    jump = m.target_action_type.str.contains(JUMP_RULE)
    if (jump.sum(), (~jump).sum()) != (15, 10):
        raise RuntimeError(f"expected 15 jump / 10 non-jump targets, got {jump.sum()}")
    res["descriptive_jump_targets"] = _criteria(m.loc[jump])
    res["descriptive_nonjump_targets"] = _criteria(m.loc[~jump])
    print(json.dumps(res, indent=1))
    return res


def main() -> None:
    """CLI entry point for ``run`` and ``score`` subcommands."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--clips", required=True)
    r.add_argument("--wasb-src", required=True)
    r.add_argument("--wasb-weights", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--scratch", default="/content/scratch")
    r.add_argument("--device", default=None)
    r.add_argument("--seqs", default=None, help="comma-separated seqs (smoke test)")
    r.add_argument("--targets", default=None, help="wasb_validation_targets.csv")
    r.add_argument("--smoke", action="store_true", help="earlier Cup final clips 0-8 only")
    s = sub.add_parser("score")
    s.add_argument("marks")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        score(args.marks)


if __name__ == "__main__":
    main()
