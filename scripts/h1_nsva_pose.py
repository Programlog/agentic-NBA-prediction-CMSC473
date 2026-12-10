"""NSVA pose pilot: does YOLO pose from 2018-19 broadcast clips improve XGBoost? (exploratory)

Plan: docs/h1_nsva_pose.md. A separate study from the frozen H1 result.

    python scripts/h1_nsva_pose.py gate      # step 1: 10 clips, decode, link, time the pipeline

Outcome columns (SHOT_MADE_FLAG, EVENT_TYPE) are written only to `data/nsva/sealed/` and are not
read by any command that runs before the plan is committed.

Result: the gate failed (every clip is NBA.com's "VIDEO NOT AVAILABLE" placeholder); see the doc.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/nsva")
REPO = ROOT / "repo"
NSVA_COMMIT = "cf93ad95b4f1be7e13c2db8802243acb4f73f37c"
NBA = ROOT / "nba"
SEALED = ROOT / "sealed"
CLIPS = ROOT / "clips"
WORK = Path("artifacts/nsva")
SEASON = "2018-19"
OUTCOME_COLUMNS = ["SHOT_MADE_FLAG", "EVENT_TYPE"]
# md5 of NBA.com's 15 s "VIDEO NOT AVAILABLE" clip (869,898 bytes), served with HTTP 200.
PLACEHOLDER_MD5 = "ba77f14c62"
URL = "https://videos.nba.com/nba/pbp/media/{date}/{game}/{event}/{uuid}_1280x720.mp4"

POSE_WEIGHTS, DET_WEIGHTS, IMGSZ = "yolo11m-pose.pt", "yolo11m.pt", 1280
BALL_CLASS, BALL_CONF, PERSON_CONF = 32, 0.10, 0.25
MIN_CONF = 0.5  # keypoint confidence, as in the pose round
SHOULDER, ELBOW, WRIST, HIP = (5, 6), (7, 8), (9, 10), (11, 12)
LOOKAHEAD = 2
WINDOW = 25


# ---------------------------------------------------------------- NSVA metadata and shot chart


def nsva_events() -> pd.DataFrame:
    """Every NSVA clip: date, game ID, event ID, uuid (pinned commit)."""
    path = REPO / "tools" / "date_gameid_eventid_uuid.txt"
    table = pd.read_csv(
        path, sep="\t", header=None, names=["date", "game_id", "event_id", "uuid"], dtype=str
    )
    table["shot_id"] = "nba:" + table.game_id + ":" + table.event_id
    return table


def nsva_games() -> list[str]:
    """NSVA regular-season game IDs in a seed-42 order over the sorted IDs (no outcomes)."""
    ids = sorted(g for g in nsva_events().game_id.unique() if g.startswith("00218"))
    return [str(g) for g in np.random.default_rng(42).permutation(ids)]


def game_chart(game_id: str) -> pd.DataFrame:
    """One game's shot chart (FGA), cached. The blind copy drops every outcome column."""
    from nba_api.stats.endpoints import shotchartdetail

    NBA.mkdir(parents=True, exist_ok=True)
    SEALED.mkdir(parents=True, exist_ok=True)
    blind = NBA / f"{game_id}_shots_blind.parquet"
    if not blind.exists():
        for attempt in range(20):
            try:
                raw = shotchartdetail.ShotChartDetail(
                    team_id=0,
                    player_id=0,
                    game_id_nullable=game_id,
                    season_nullable=SEASON,
                    context_measure_simple="FGA",
                    season_type_all_star="Regular Season",
                    timeout=60,
                ).shot_chart_detail.get_data_frame()
                break
            except Exception as error:  # network: wait and retry the same request
                print("chart retry", game_id, attempt, type(error).__name__, flush=True)
                time.sleep(min(60, 10 * (attempt + 1)))
        else:
            raise RuntimeError(f"shot chart retries exhausted for {game_id}")
        raw["GAME_ID"] = raw.GAME_ID.astype(str).str.zfill(10)
        raw["shot_id"] = "nba:" + raw.GAME_ID + ":" + raw.GAME_EVENT_ID.astype(str)
        raw[["shot_id", *OUTCOME_COLUMNS]].to_parquet(
            SEALED / f"{game_id}_outcomes.parquet", index=False
        )
        raw.drop(columns=OUTCOME_COLUMNS).to_parquet(blind, index=False)
        time.sleep(0.6)
    shots = pd.read_parquet(blind)
    if set(OUTCOME_COLUMNS) & set(shots):
        raise RuntimeError("blind shot chart carries outcome columns")
    return shots


def linked(game_ids: list[str]) -> pd.DataFrame:
    """Shot-chart rows joined to NSVA clips on (game ID, event ID); reports the link rate."""
    shots = pd.concat([game_chart(g) for g in game_ids], ignore_index=True)
    events = nsva_events()
    return shots.merge(events, on="shot_id", how="left", validate="one_to_one")


# ---------------------------------------------------------------- download and decode


def download(row, out: Path) -> dict:
    """One clip; network errors are retried on the same clip, never counted as data failures."""
    import requests

    url = URL.format(date=row.date, game=row.game_id, event=row.event_id, uuid=row.uuid)
    for attempt in range(20):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        except requests.RequestException as error:
            print("network retry", attempt, type(error).__name__, flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
            continue
        if r.status_code in (429,) or r.status_code >= 500:
            print("network retry", attempt, r.status_code, flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
            continue
        if r.status_code != 200:
            return {"download_status": f"http_{r.status_code}", "bytes": len(r.content)}
        out.write_bytes(r.content)
        md5 = hashlib.md5(r.content).hexdigest()
        status = "placeholder" if md5.startswith(PLACEHOLDER_MD5) else "ok"
        return {"download_status": status, "bytes": len(r.content), "md5": md5}
    raise RuntimeError(f"network retries exhausted for {url}")


def read_frames(path: Path) -> tuple[list[np.ndarray], float]:
    """Decode every frame of a clip; returns ``(frames, fps)``."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, float(fps)


def decode_check(frames: list[np.ndarray], fps: float) -> dict:
    """Real game video vs a placeholder: enough frames and frames that change."""
    if not frames:
        return {"decode_status": "no_frames", "n_frames": 0}
    h, w = frames[0].shape[:2]
    idx = np.linspace(0, len(frames) - 1, min(10, len(frames))).astype(int)
    small = [frames[i][::8, ::8].astype(float) for i in idx]
    motion = float(np.mean([np.abs(a - b).mean() for a, b in zip(small, small[1:])] or [0]))
    texture = float(np.mean([s.std() for s in small]))
    real = len(frames) / max(fps, 1) >= 2 and motion > 1.0 and texture > 20
    return {
        "decode_status": "video" if real else "placeholder_or_static",
        "n_frames": len(frames),
        "fps": fps,
        "width": w,
        "height": h,
        "duration_s": len(frames) / max(fps, 1),
        "motion": motion,
        "texture": texture,
    }


# ---------------------------------------------------------------- per-frame detection


def load_models():
    """Load the YOLO pose and object-detection models."""
    from ultralytics import YOLO

    return YOLO(POSE_WEIGHTS), YOLO(DET_WEIGHTS)


def detect(models, frame: np.ndarray) -> dict:
    """People with keypoints (pose model) and the most confident ball (detection model)."""
    pose_model, det_model = models
    p = pose_model.predict(frame, imgsz=IMGSZ, conf=PERSON_CONF, verbose=False, device="cpu")[0]
    d = det_model.predict(
        frame, imgsz=IMGSZ, conf=BALL_CONF, classes=[BALL_CLASS], verbose=False, device="cpu"
    )[0]
    people = []
    if p.keypoints is not None and len(p.boxes):
        for box, kp in zip(p.boxes.xyxy.numpy(), p.keypoints.data.numpy()):
            people.append({"box": box.round(1).tolist(), "kp": kp.round(2).tolist()})
    ball = None
    if len(d.boxes):
        i = int(np.argmax(d.boxes.conf.numpy()))
        x1, y1, x2, y2 = d.boxes.xyxy.numpy()[i]
        ball = [float(x1), float(y1), float(x2), float(y2), float(d.boxes.conf.numpy()[i])]
    return {"people": people, "ball": ball}


def _kp(person, i):
    kp = np.asarray(person["kp"], dtype=float)
    return kp[i, :2] if kp[i, 2] >= MIN_CONF else None


def _ball_centre_width(ball):
    x1, y1, x2, y2 = ball[:4]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2]), max(x2 - x1, y2 - y1)


def wrist_dists(person, ball) -> list[float]:
    """Distances from the ball centre to each confidently detected wrist."""
    centre, _ = _ball_centre_width(ball)
    return [float(np.linalg.norm(centre - w)) for i in WRIST if (w := _kp(person, i)) is not None]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def holder(frame_det: dict):
    """Index of the person with a wrist within one ball width of the ball centre, if any."""
    ball = frame_det["ball"]
    if ball is None:
        return None
    _, width = _ball_centre_width(ball)
    best, best_d = None, np.inf
    for i, person in enumerate(frame_det["people"]):
        d = wrist_dists(person, ball)
        if d and min(d) < best_d:
            best, best_d = i, min(d)
    return best if best_d <= width else None


def match(people, box):
    """Index of the person whose box best overlaps ``box`` (IoU >= 0.3), else None."""
    scores = [_iou(p["box"], box) for p in people]
    return int(np.argmax(scores)) if scores and max(scores) >= 0.3 else None


def separated(person, ball) -> bool:
    """Section 18's rule: ball centre more than one ball width from both (visible) wrists."""
    d = wrist_dists(person, ball)
    _, width = _ball_centre_width(ball)
    return len(d) > 0 and min(d) > width


def above_shoulder(person, ball) -> bool:
    """True if the ball centre is above the higher visible shoulder."""
    centre, _ = _ball_centre_width(ball)
    shoulders = [p for p in (_kp(person, i) for i in SHOULDER) if p is not None]
    return bool(shoulders) and centre[1] < min(s[1] for s in shoulders)


class ReleaseScan:
    """Online, first-occurrence release detector over frames fed in order.

    The shooter is the last person seen holding the ball (a wrist within one ball width).
    Candidate frame f: that holder was holding within the previous 3 frames, and at f the ball
    centre is above the holder's shoulders and more than one ball width from both wrists. The
    candidate is confirmed if, in each of the next LOOKAHEAD frames where the ball and the
    holder are found, the ball is still separated and not lower than at f. The first confirmed
    candidate is the release; nothing depends on where the clip ends.
    """

    def __init__(self):
        self.dets: list[dict] = []
        self.hold: tuple[int, list] | None = None  # (frame, holder box)
        self.pending: list[tuple[int, list]] = []  # candidates waiting for lookahead
        self.release: tuple[int, list] | None = None

    def feed(self, det: dict) -> bool:
        """Add the next frame's detections; True once a release candidate is confirmed for
        ``LOOKAHEAD``
        frames (it is then stored in ``self.release``).
        """
        f = len(self.dets)
        self.dets.append(det)
        survivors = []
        for cand in self.pending:  # earliest first, so the first confirmed is the earliest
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
        if ball is None or self.hold is None or f - self.hold[0] > 3:
            return False
        i = match(det["people"], self.hold[1])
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
        i = match(det["people"], cand[1])
        if i is None:
            return True
        centre, _ = _ball_centre_width(det["ball"])
        base_centre, _ = _ball_centre_width(base["ball"])
        return separated(det["people"][i], det["ball"]) and centre[1] <= base_centre[1] + 2


# ---------------------------------------------------------------- step 1 gate


def gate() -> None:
    """Feasibility gate on three games: link shot-chart FGAs to NSVA clips, then run the release
    scan
    on a seeded sample of jump shots; writes the link stats and per-clip results to ``WORK``.
    """
    WORK.mkdir(parents=True, exist_ok=True)
    CLIPS.mkdir(parents=True, exist_ok=True)
    games = nsva_games()[:3]
    table = linked(games)
    has_clip = table.uuid.notna()
    same_date = (
        pd.to_datetime(table.GAME_DATE, format="%Y%m%d").dt.strftime("%Y/%m/%d") == table.date
    )
    link = {
        "games": games,
        "chart_fga": len(table),
        "fga_with_nsva_clip": int(has_clip.sum()),
        "link_rate": float(has_clip.mean()),
        "date_agrees": int((same_date & has_clip).sum()),
        "nsva_events_in_games": int(nsva_events().game_id.isin(games).sum()),
    }
    print(link)
    (WORK / "gate_link.json").write_text(json.dumps(link, indent=1))
    table = table.loc[has_clip]
    jump = table.loc[table.ACTION_TYPE.str.contains("Jump Shot|Fadeaway|Pullup|Step Back")]
    rng = np.random.default_rng(42)
    ids = sorted(jump.shot_id)
    sample = sorted(rng.choice(ids, 10, replace=False))
    print("nsva clips", len(nsva_events()), "linked FGA", len(table), "jump", len(jump))
    models = load_models()
    rows = []
    for shot_id in sample:
        row = jump.set_index("shot_id").loc[shot_id]
        rec = {"shot_id": shot_id}
        path = CLIPS / f"{shot_id.replace(':', '_')}.mp4"
        t0 = time.perf_counter()
        rec.update(download(row, path))
        rec["t_download"] = time.perf_counter() - t0
        if rec["download_status"] != "ok":  # placeholder or HTTP error: no pose scan
            rows.append(rec)
            print(rec, flush=True)
            path.unlink(missing_ok=True)
            continue
        t1 = time.perf_counter()
        frames, fps = read_frames(path)
        rec.update(decode_check(frames, fps))
        rec["t_decode"] = time.perf_counter() - t1
        import cv2

        cv2.imwrite(str(WORK / f"gate_first_{shot_id.replace(':', '_')}.jpg"), frames[0])
        scan, t2 = ReleaseScan(), time.perf_counter()
        for frame in frames:
            if scan.feed(detect(models, frame)):
                break
        rec["t_scan"] = time.perf_counter() - t2
        rec["frames_scanned"] = len(scan.dets)
        rec["release_frame"] = scan.release[0] if scan.release else None
        rec["ball_found_rate"] = float(np.mean([d["ball"] is not None for d in scan.dets]))
        rec["t_per_frame"] = rec["t_scan"] / max(1, len(scan.dets))
        rows.append(rec)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        path.unlink()
    pd.DataFrame(rows).to_csv(WORK / "gate.csv", index=False)
    (WORK / "gate_sample.json").write_text(json.dumps(sample, indent=1))


if __name__ == "__main__":
    {"gate": gate}[sys.argv[1]]()
