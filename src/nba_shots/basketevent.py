"""BasketEvent 2025-26 clips: shot events matched to NBA records and release-time box features.

Each clip's JSON has per-frame [x, y, w, h] boxes for players (with jersey colour) and the
ball, and the shot event (play-by-play V3 fields) attached to the shooter. Release is found
from the boxes alone, so features exist for labeled clips with or without video.
"""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import BOX_FEATURES, environment, utc_now, write_json
from .data import add_player_history, assign_splits, normalize_game_id
from .vision import normalize_recent

REPO = "zaywas/BasketEvent"
SEASON = "2025-26"
COHORT = "basketevent_2025_26"
FPS = 25.0
SHOT_ACTIONS = {"Made Shot", "Missed Shot"}
HAND_REACH = 0.25  # ball centre within the shooter box widened by a quarter box per side
RISE_BH, RISE_FRAMES = 0.3, 7  # then the ball climbs 0.3 box heights within 7 frames
SPEED_FRAMES, FLIGHT_FRAMES = 5, 4
STANCE_FRAMES = (20, 9)  # 0.4-0.8 s before release
STEADY_RATIO = 2.0  # a player's box more than 2x shorter or taller than usual is a glitch
# The broadcast camera looks down at the court, so a step toward or away from it moves the
# feet fewer pixels than a sideways step; vertical gaps are stretched by this factor.
DEPTH_STRETCH = 2.0  # chosen on training games; 1.0-4.0 differed by under 0.0006 CV Brier
FEATURE_COLUMNS = sorted(BOX_FEATURES)
EVENT_KEY = ["period", "clock", "description"]


def boxes(entity: dict) -> np.ndarray:
    """Per-frame [x, y, w, h]; missing or empty boxes become NaN rows."""
    raw = entity.get("trajectory") or []
    if isinstance(raw, str):
        raw = json.loads(raw)
    result = np.full((len(raw), 4), np.nan)
    for i, box in enumerate(raw):
        if isinstance(box, list) and len(box) == 4 and None not in box and min(box[2:]) > 0:
            result[i] = box
    return result


def steady(track: np.ndarray) -> np.ndarray:
    """Blank boxes far from the player's usual height in the clip.

    The detector sometimes locks onto a hand or a fragment of the player for a few frames; the
    box shrinks to about a tenth of its height, and every body-height unit blows up with it.
    """
    h = track[:, 3]
    if not np.isfinite(h).any():
        return track
    usual = np.nanmedian(h)
    with np.errstate(invalid="ignore"):
        glitch = (h < usual / STEADY_RATIO) | (h > usual * STEADY_RATIO)
    result = track.copy()
    result[glitch] = np.nan
    return result


def _feet(box: np.ndarray) -> np.ndarray:
    return box[..., :2] + box[..., 2:] * [0.5, 1.0]


def _centre(box: np.ndarray) -> np.ndarray:
    return box[..., :2] + box[..., 2:] / 2


def _at(track: np.ndarray, frame: int) -> np.ndarray:
    return track[frame] if 0 <= frame < len(track) else np.full(4, np.nan)


def _xyxy(box: np.ndarray) -> str | None:
    return (
        json.dumps([round(float(v), 1) for v in [*box[:2], *(box[:2] + box[2:])]])
        if (np.isfinite(box).all())
        else None
    )


def release_frame(shooter: np.ndarray, ball: np.ndarray) -> int | None:
    """Last frame with the ball at the shooter's hands that is followed by the ball climbing."""
    n = min(len(shooter), len(ball))
    x, y, w, h = shooter[:n].T
    bx, by = _centre(ball[:n]).T
    with np.errstate(invalid="ignore"):
        held = (
            (bx > x - HAND_REACH * w)
            & (bx < x + (1 + HAND_REACH) * w)
            & (by > y - HAND_REACH * h)
            & (by < y + h)
        )
    for k in np.flatnonzero(held)[::-1]:
        ahead = by[k + 1 : k + 1 + RISE_FRAMES]
        ahead = ahead[np.isfinite(ahead)]
        if len(ahead) >= 3 and ahead[-1] < by[k] - RISE_BH * h[k]:
            return int(k)
    return None


def _stance(track: np.ndarray, r: int) -> np.ndarray:
    """Boxes 0.4-0.8 s before release, before the arms go up."""
    return track[max(0, r - STANCE_FRAMES[0]) : max(0, r - STANCE_FRAMES[1])]


def _court_distance(a: np.ndarray, b: np.ndarray, h: float) -> float:
    """Feet-to-feet distance in body heights, undoing the camera's vertical foreshortening."""
    dx, dy = _feet(a) - _feet(b)
    return float(np.hypot(dx, dy * DEPTH_STRETCH) / h)


def clip_features(clip: dict, shooter_key: str) -> dict:
    """Box features at release, in shooter body heights (bh); NaN where not measurable."""
    values = {name: np.nan for name in FEATURE_COLUMNS}
    empty = {**values, "release_frame": None, "shooter_box": None, "defender_box": None}
    shooter, ball = steady(boxes(clip[shooter_key])), boxes(clip.get("ball") or {})
    if not np.isfinite(ball).any():
        return {**empty, "box_status": "no_ball"}
    r = release_frame(shooter, ball)
    if r is None:
        return {**empty, "box_status": "release_not_found"}
    # Raised arms make the release box about a third taller, so the unit is the standing box.
    stance = _stance(shooter, r)
    h = np.nanmedian(stance[:, 3]) if np.isfinite(stance).any() else np.nanmedian(shooter[:r, 3])
    feet = _feet(shooter[r])
    values["release_height_bh"] = (feet[1] - _centre(ball[r])[1]) / h
    if np.isfinite(stance).any():
        values["jump_bh"] = (np.nanmedian(_feet(stance)[:, 1]) - feet[1]) / h
    flight = _centre(_at(ball, r + FLIGHT_FRAMES))
    values["ball_rise_bhps"] = (_centre(ball[r])[1] - flight[1]) / h * FPS / FLIGHT_FRAMES
    toward_basket = np.sign(flight[0] - _centre(ball[r])[0])

    team = clip[shooter_key].get("jersey_color")
    others = [
        (steady(boxes(v)), team is not None and v.get("jersey_color") not in (None, team))
        for k, v in clip.items()
        if k not in (shooter_key, "ball") and isinstance(v, dict)
    ]
    opponents = [(track, _court_distance(_at(track, r), shooter[r], h)) for track, o in others if o]
    opponents = [(track, d) for track, d in opponents if np.isfinite(d)]
    defender = None
    if opponents:
        defender, nearest = min(opponents, key=lambda pair: pair[1])
        values["defender_distance_bh"] = nearest
        values["defenders_within_1bh"] = float(sum(d <= 1 for _, d in opponents))
        if toward_basket:  # the ball's sideways flight shows which side the basket is on
            side = np.sign(_feet(_at(defender, r))[0] - feet[0])
            values["defender_in_front"] = float(side == toward_basket)
        # A contesting defender raises the arms, which makes the box taller than when standing.
        standing = _stance(defender, r)[:, 3]
        if np.isfinite(standing).any():
            values["defender_hand_up"] = _at(defender, r)[3] / np.nanmedian(standing)
    p = r - SPEED_FRAMES
    if p >= 0:
        if defender is not None:
            earlier = _court_distance(_at(defender, p), shooter[p], h)
            values["defender_closing_bhps"] = (earlier - nearest) * FPS / SPEED_FRAMES
        # Subtract everyone else's median motion so camera pans do not count as movement.
        moves = [_feet(_at(track, r)) - _feet(_at(track, p)) for track, _ in others]
        moves = [m for m in moves if np.isfinite(m).all()]
        own = feet - _feet(shooter[p])
        if moves and np.isfinite(own).all():
            relative = own - np.median(moves, axis=0)
            values["shooter_speed_bhps"] = np.linalg.norm(relative) / h * FPS / SPEED_FRAMES
    return {
        **{k: float(v) for k, v in values.items()},
        "release_frame": r,
        "shooter_box": _xyxy(shooter[r]),
        "defender_box": None if defender is None else _xyxy(_at(defender, r)),
        "box_status": "ok",
    }


def clip_rows(path: str, clip: dict) -> list[dict]:
    """One row per distinct shot event in a clip; ambiguous clips keep NaN features."""
    holders: dict[tuple, list[str]] = {}
    for key, entity in clip.items():
        event = entity.get("event") if isinstance(entity, dict) else None
        if key != "ball" and isinstance(event, dict) and event.get("actionType") in SHOT_ACTIONS:
            holders.setdefault(tuple(event.get(f) for f in EVENT_KEY), []).append(key)
    rows = []
    for event_key, keys in sorted(holders.items(), key=str):
        if len(holders) > 1:
            features = {"box_status": "multiple_shot_events"}
        elif len(keys) > 1:
            features = {"box_status": "ambiguous_shooter"}
        else:
            features = clip_features(clip, keys[0])
        action = clip[keys[0]]["event"]["actionType"]
        rows.append({"clip": path, **dict(zip(EVENT_KEY, event_key)), "action": action, **features})
    return rows


# ---------------------------------------------------------------- causal variants (opt-in, round 4)
# Nothing above calls these; the frozen H1 pipeline is unchanged. See docs/h1_round4.md.

PRE_RELEASE_FEATURES = sorted(BOX_FEATURES - {"ball_rise_bhps", "defender_in_front"})


def steady_causal(track: np.ndarray) -> np.ndarray:
    """steady() that judges frame i only against the player's box heights in frames 0..i."""
    h = track[:, 3]
    result = track.copy()
    seen: list[float] = []
    for i, height in enumerate(h):
        if not np.isfinite(height):
            continue
        seen.append(height)
        usual = float(np.median(seen))
        if height < usual / STEADY_RATIO or height > usual * STEADY_RATIO:
            result[i] = np.nan
    return result


def release_candidates(shooter: np.ndarray, ball: np.ndarray, lookahead: int) -> list[int]:
    """Frames with the ball at the shooter's hands that it then climbs from within `lookahead`
    frames; each decision reads frames <= k + lookahead only. lookahead=7 is release_frame's
    rule."""
    if lookahead < 1:
        raise ValueError("a climb needs at least one frame of lookahead")
    n = min(len(shooter), len(ball))
    x, y, w, h = shooter[:n].T
    bx, by = _centre(ball[:n]).T
    with np.errstate(invalid="ignore"):
        held = (
            (bx > x - HAND_REACH * w)
            & (bx < x + (1 + HAND_REACH) * w)
            & (by > y - HAND_REACH * h)
            & (by < y + h)
        )
    need, rise = min(3, lookahead), RISE_BH * lookahead / RISE_FRAMES
    found = []
    for k in np.flatnonzero(held):
        ahead = by[k + 1 : k + 1 + lookahead]
        ahead = ahead[np.isfinite(ahead)]
        if len(ahead) >= need and ahead[-1] < by[k] - rise * h[k]:
            found.append(int(k))
    return found


def release_frame_lookahead(
    shooter: np.ndarray, ball: np.ndarray, lookahead: int = 2, select: str = "last"
) -> int | None:
    """Release with at most `lookahead` frames read past each candidate; "last" picks the last
    candidate in the clip (depends on where the clip ends), "first" is the online choice."""
    found = release_candidates(shooter, ball, lookahead)
    if not found:
        return None
    if select not in ("last", "first"):
        raise ValueError("select is 'last' or 'first'")
    return found[-1] if select == "last" else found[0]


def candidate_episodes(candidates: list[int], gap: int = 10) -> int:
    """Runs of candidates whose consecutive members are at most `gap` frames apart."""
    return 0 if not candidates else 1 + int((np.diff(candidates) > gap).sum())


def pre_release_features(
    shooter: np.ndarray, ball: np.ndarray, others: list[tuple[np.ndarray, bool]], r: int
) -> dict:
    """The seven pre-release box features at release r, reading only frames <= r of every track.

    The same arithmetic as clip_features; tracks are cut at r first so no later frame is read.
    """
    shooter, ball = shooter[: r + 1], ball[: r + 1]
    others = [(track[: r + 1], o) for track, o in others]
    values = {name: np.nan for name in PRE_RELEASE_FEATURES}
    stance = _stance(shooter, r)
    h = np.nanmedian(stance[:, 3]) if np.isfinite(stance).any() else np.nanmedian(shooter[:r, 3])
    feet = _feet(shooter[r])
    values["release_height_bh"] = (feet[1] - _centre(ball[r])[1]) / h
    if np.isfinite(stance).any():
        values["jump_bh"] = (np.nanmedian(_feet(stance)[:, 1]) - feet[1]) / h
    opponents = [(track, _court_distance(_at(track, r), shooter[r], h)) for track, o in others if o]
    opponents = [(track, d) for track, d in opponents if np.isfinite(d)]
    defender = None
    if opponents:
        defender, nearest = min(opponents, key=lambda pair: pair[1])
        values["defender_distance_bh"] = nearest
        values["defenders_within_1bh"] = float(sum(d <= 1 for _, d in opponents))
        standing = _stance(defender, r)[:, 3]
        if np.isfinite(standing).any():
            values["defender_hand_up"] = _at(defender, r)[3] / np.nanmedian(standing)
    p = r - SPEED_FRAMES
    if p >= 0:
        if defender is not None:
            earlier = _court_distance(_at(defender, p), shooter[p], h)
            values["defender_closing_bhps"] = (earlier - nearest) * FPS / SPEED_FRAMES
        moves = [_feet(_at(track, r)) - _feet(_at(track, p)) for track, _ in others]
        moves = [m for m in moves if np.isfinite(m).all()]
        own = feet - _feet(shooter[p])
        if moves and np.isfinite(own).all():
            relative = own - np.median(moves, axis=0)
            values["shooter_speed_bhps"] = np.linalg.norm(relative) / h * FPS / SPEED_FRAMES
    return {k: float(v) for k, v in values.items()}


def clip_features_causal(
    clip: dict, shooter_key: str, lookahead: int = 2, causal_filter: bool = True
) -> dict:
    """Seven pre-release box features with causal filtering and a K-frame release lookahead."""
    filt = steady_causal if causal_filter else steady
    empty = {name: np.nan for name in PRE_RELEASE_FEATURES}
    shooter, ball = filt(boxes(clip[shooter_key])), boxes(clip.get("ball") or {})
    if not np.isfinite(ball).any():
        return {**empty, "release_frame": None, "episodes": 0, "box_status": "no_ball"}
    found = release_candidates(shooter, ball, lookahead)
    episodes = candidate_episodes(found)
    if not found:
        return {**empty, "release_frame": None, "episodes": 0, "box_status": "release_not_found"}
    r = found[-1]
    team = clip[shooter_key].get("jersey_color")
    others = [
        (filt(boxes(v)), team is not None and v.get("jersey_color") not in (None, team))
        for k, v in clip.items()
        if k not in (shooter_key, "ball") and isinstance(v, dict)
    ]
    features = pre_release_features(shooter, ball, others, r)
    return {**features, "release_frame": r, "episodes": episodes, "box_status": "ok"}


def match_events(events: pd.DataFrame, plays: pd.DataFrame) -> pd.Series:
    """NBA event number for each clip event; NaN unless exactly one field goal matches."""
    plays = plays.loc[plays.isFieldGoal.eq(1), ["actionNumber", *EVENT_KEY]].copy()
    plays["description"] = plays.description.str.strip()
    unique = plays.drop_duplicates(EVENT_KEY, keep=False)
    keys = events[EVENT_KEY].assign(
        period=pd.to_numeric(events.period, errors="coerce"),
        description=events.description.astype(str).str.strip(),
    )
    return keys.merge(unique, on=EVENT_KEY, how="left").actionNumber.set_axis(events.index)


def game_rows(clips: dict[str, dict], plays: pd.DataFrame) -> pd.DataFrame:
    columns = ["clip", *EVENT_KEY, "action", "box_status", "release_frame", *FEATURE_COLUMNS]
    rows = [row for path, clip in sorted(clips.items()) for row in clip_rows(path, clip)]
    frame = pd.DataFrame(rows).reindex(columns=columns + ["shooter_box", "defender_box"])
    frame["game_event_id"] = match_events(frame, plays) if len(frame) else []
    # A shot shown in several clips keeps one row, preferring a clip where release was found.
    frame["duplicate_clips"] = frame.groupby("game_event_id")["clip"].transform("size") - 1
    frame = frame.sort_values(["game_event_id", "box_status", "clip"], key=_ok_first)
    keep = frame.game_event_id.isna() | ~frame.duplicated("game_event_id")
    return frame.loc[keep].sort_values("clip").reset_index(drop=True)


def _ok_first(column: pd.Series) -> pd.Series:
    return column.ne("ok") if column.name == "box_status" else column


def _has_shot(clip: dict) -> bool:
    return any(
        isinstance(v, dict)
        and isinstance(v.get("event"), dict)
        and v["event"].get("actionType") in SHOT_ACTIONS
        for v in clip.values()
    )


def shot_family(action: str) -> str:
    """Coarse shot type from the NBA action type; release mechanics differ most between these."""
    action = action.lower()
    for family, word in [
        ("dunk", "dunk"),
        ("layup", "layup"),
        ("layup", "finger roll"),
        ("hook", "hook"),
        ("floater", "floating"),
    ]:
        if word in action:
            return family
    return "jump"


def _chart_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Shot type, zone and court position (tenths of feet) from the NBA shot chart."""
    action = raw.ACTION_TYPE.astype(str)
    return pd.DataFrame(
        {
            "shot_id": "nba:"
            + raw.GAME_ID.map(normalize_game_id)
            + ":"
            + raw.GAME_EVENT_ID.astype(str),
            "action_type": action,
            "shot_family": action.map(shot_family),
            "shot_zone": raw.SHOT_ZONE_BASIC.astype(str),
            "shot_area": raw.SHOT_ZONE_AREA.astype(str),
            "loc_x": pd.to_numeric(raw.LOC_X),
            "loc_y": pd.to_numeric(raw.LOC_Y),
        }
    )


def blocked_events(plays: pd.DataFrame) -> set[int]:
    """Field goals logged with a block at the same period and clock.

    A block lands within the frames that release detection and ball rise look at, so it can
    shape the release features; such shots are always misses.
    """
    blocks = plays.loc[plays.description.str.contains("BLOCK", na=False), ["period", "clock"]]
    shots = plays.loc[plays.isFieldGoal.eq(1)].merge(
        blocks.drop_duplicates(), on=["period", "clock"]
    )
    return set(shots.actionNumber.astype(int))


def _game_events(shot_file: Path, videos: set[str]) -> pd.DataFrame:
    """Features for one collected game, recomputed from its saved labels."""
    game = shot_file.name[:10]
    with gzip.open(shot_file.with_name(f"{game}_labels.json.gz"), "rt") as stream:
        clips = json.load(stream)
    plays = pd.read_csv(shot_file.with_name(f"{game}_plays.csv"), dtype={"clock": str})
    split = json.loads(shot_file.with_name(f"{game}.json").read_text())["split"]
    rows = game_rows(clips, plays)
    blocked = blocked_events(plays)
    return rows.assign(
        game_id=game,
        blocked=rows.game_event_id.isin(blocked),
        has_video=rows["clip"].astype(str).str.removesuffix(".json").isin(videos),
        basketevent_split=split,
    )


def collect_basketevent(output: str | Path, limit: int | None = None) -> dict:
    """Download labels one game at a time; keep shot clips gzipped beside NBA records; resumable.

    Features are computed later by prepare-basketevent, so changing them needs no download.
    """
    from huggingface_hub import HfApi, snapshot_download
    from nba_api.stats.endpoints import playbyplayv3, shotchartdetail

    output = Path(output)
    games_dir = output / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    log = output / "retrieval.jsonl"
    info = HfApi().dataset_info(REPO)
    files = [s.rfilename for s in info.siblings]
    source = output / "source.json"
    if source.exists() and json.loads(source.read_text())["revision"] != info.sha:
        raise ValueError("BasketEvent changed since collection began; use a new output")
    videos = {f.removesuffix(".mp4") for f in files if f.endswith(".mp4")}
    games = sorted({tuple(f.split("/")[:2]) for f in files if f.count("/") == 2})
    write_json(
        source,
        {
            "repository": REPO,
            "revision": info.sha,
            "season": SEASON,
            "games": len(games),
            "videos": sorted(videos),
        },
    )
    counts = {"done": 0, "skipped": 0, "failed": 0}
    for split, game in games[:limit]:
        marker = games_dir / f"{game}.json"
        if marker.exists():
            counts["skipped"] += 1
            continue
        record = {"game_id": game, "split": split, "retrieved_at": utc_now()}
        workdir = Path(tempfile.mkdtemp(prefix="basketevent_"))
        try:
            snapshot_download(
                REPO,
                repo_type="dataset",
                revision=info.sha,
                allow_patterns=[f"{split}/{game}/*.json"],
                local_dir=workdir,
            )
            clips = {
                # as_posix and utf-8 keep clip keys and names identical on Windows
                p.relative_to(workdir).as_posix(): json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((workdir / split / game).glob("*.json"))
            }
            clips = {path: clip for path, clip in clips.items() if _has_shot(clip)}
            plays = playbyplayv3.PlayByPlayV3(game_id=game, timeout=30).get_data_frames()[0]
            plays = plays[["actionNumber", "isFieldGoal", *EVENT_KEY]]
            rows = game_rows(clips, plays)
            raw = shotchartdetail.ShotChartDetail(
                team_id=0,
                player_id=0,
                game_id_nullable=game,
                season_nullable=SEASON,
                context_measure_simple="FGA",
                season_type_all_star="Regular Season",
                timeout=30,
            ).shot_chart_detail.get_data_frame()
            if raw.empty:
                raise ValueError("NBA returned no shot attempts for this game")
            raw.to_csv(games_dir / f"{game}_shots.csv", index=False)
            plays.to_csv(games_dir / f"{game}_plays.csv", index=False)
            with gzip.open(games_dir / f"{game}_labels.json.gz", "wt") as stream:
                json.dump(clips, stream)
            record.update(
                {
                    "status": "ok",
                    "shot_clips": len(clips),
                    "shot_events": len(rows),
                    "matched": int(rows.game_event_id.notna().sum()),
                    "release_found": int(rows.box_status.eq("ok").sum()),
                }
            )
            write_json(marker, record)
            counts["done"] += 1
        except Exception as error:
            record.update({"status": "error", "error": str(error)})
            counts["failed"] += 1
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        with log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        time.sleep(0.6)
    return {**counts, "revision": info.sha, "log": str(log)}


def prepare_basketevent(collection: str | Path, output: str | Path, config: dict) -> dict:
    """Cohort = NBA shot records whose clip has a detected release; box features separately.

    Shots without a release are dropped rather than kept with blank features: a clip holding
    several shots is usually a miss and its putback, so blank features would leak the outcome.
    """
    from nba_api.stats.static import teams

    collection, output = Path(collection), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new cohort directory; do not rewrite frozen game splits")
    shot_files = sorted((collection / "games").glob("*_shots.csv"))
    if not shot_files:
        raise ValueError("No collected games; run collect-basketevent first")
    raw = pd.concat([pd.read_csv(p, dtype={"GAME_ID": str}) for p in shot_files])
    videos = set(json.loads((collection / "source.json").read_text())["videos"])
    events = pd.concat([_game_events(p, videos) for p in shot_files], ignore_index=True)
    abbreviations = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
    raw = raw.reset_index(drop=True)
    shots = normalize_recent(raw, SEASON, abbreviations).merge(
        _chart_columns(raw), on="shot_id", how="left", validate="one_to_one"
    )
    matched = events.dropna(subset=["game_event_id"]).copy()
    matched["shot_id"] = (
        "nba:" + matched.game_id + ":" + matched.game_event_id.astype(int).astype(str)
    )
    if matched.shot_id.duplicated().any() or not set(matched.shot_id) <= set(shots.shot_id):
        raise ValueError("Clip events must match logged shot attempts one to one")
    labeled = matched.merge(shots[["shot_id", "y_true"]], on="shot_id")
    matched = matched.loc[matched.box_status.eq("ok")]
    shots = shots.loc[shots.shot_id.isin(matched.shot_id)].assign(cohort=COHORT)
    shots = shots.merge(matched[["shot_id", "blocked"]], on="shot_id", validate="one_to_one")
    shots, splits = assign_splits(shots, config["train_fraction"], config["validation_fraction"])
    if config["include_player_history"]:
        shots = add_player_history(shots)
    output.mkdir(parents=True)
    shots.to_parquet(output / "shots.parquet", index=False)
    kept = ["shot_id", "box_status", "basketevent_split", "has_video", "clip", "release_frame"]
    kept += ["shooter_box", "defender_box", *FEATURE_COLUMNS]
    matched[kept].to_parquet(output / "box_features.parquet", index=False)
    write_json(output / "splits.json", splits)
    write_json(output / "config.json", config)
    write_json(
        output / "audit.json",
        {
            "source": json.loads((collection / "source.json").read_text()),
            "prepared_at": utc_now(),
            "games": int(shots.game_id.nunique()),
            "shots": len(shots),
            "make_rate": float(shots.y_true.mean()),
            "date_min": shots.game_date.min(),
            "date_max": shots.game_date.max(),
            "clip_shot_events": len(events),
            # Matching must not succeed more often for makes than for misses.
            "match_rate_by_action": events.groupby("action")
            .game_event_id.apply(lambda s: float(s.notna().mean()))
            .to_dict(),
            "duplicate_clips_dropped": int(events.duplicate_clips.clip(lower=0).sum()),
            # Only "ok" shots enter the cohort; the others are reported, not modeled.
            "status_counts": labeled.box_status.value_counts().to_dict(),
            "make_rate_by_status": labeled.groupby("box_status").y_true.mean().to_dict(),
            "found_rate_by_outcome": labeled.groupby("y_true")
            .box_status.apply(lambda s: float(s.eq("ok").mean()))
            .rename(index=str)
            .to_dict(),
            "blocked_shots": int(shots.blocked.sum()),
            "family_counts": {
                family: {"shots": len(y), "make_rate": float(y.mean())}
                for family, y in shots.groupby("shot_family").y_true
            },
            "with_video": int(matched.has_video.sum()),
            "environment": environment(),
        },
    )
    return {
        "shots": str(output / "shots.parquet"),
        "features": str(output / "box_features.parquet"),
        "rows": len(shots),
    }
