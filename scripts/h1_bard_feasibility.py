"""BARD (2024-25) feasibility gate for a held-out pose test. Feasibility only: no model, no plan.

Doc: docs/h1_bard_feasibility.md.

    python scripts/h1_bard_feasibility.py gate     # gates A-C on 10 clips + whole-dataset counts
    python scripts/h1_bard_feasibility.py timing   # download + pose + ball on 27 frames, one clip

Outcomes stay sealed:
- BARD labels: only the `action` field is read to pick clips. For `result` the code checks only
  whether the field is present (not None); its value is never read, printed or stored.
- The clip URL's `title` parameter is NBA.com's play-by-play text ("MISS ..." / "(21 PTS)"), an
  outcome source. Only `GameID` and `GameEventID` are parsed from the URL.
- Shot-chart outcome columns go to `data/bard/sealed/` on arrival (reused NSVA code) and are not
  read here.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import h1_nsva_pose as nsva  # same folder: placeholder fingerprint, decode check, detectors
import numpy as np
import pandas as pd

ROOT = Path("data/bard")
HF = ROOT / "hf"
CLIPS = ROOT / "clips"
FRAMES = ROOT / "gate_frames"
WORK = Path("artifacts/bard")
HF_REPO = "GabrieleGiudici/BARD"
HF_REVISION = "d98a075d42c46518cf5b3c7255cb4c6d207adeef"  # pinned dataset commit
SHOT_ACTIONS = {"2PT Shot", "3PT Shot"}
PLACEHOLDER_BYTES = 869_898
N_TIMING_FRAMES = 27

# Reuse the NSVA shot-chart fetcher (blind copy + sealed outcomes) for 2024-25.
nsva.NBA = ROOT / "nba"
nsva.SEALED = ROOT / "sealed"
nsva.SEASON = "2024-25"


def clips() -> pd.DataFrame:
    """One row per BARD clip: clip ID (HF path), game ID, event ID, action list. No outcomes."""
    urls = pd.read_csv(HF / "dataset.csv", sep=";")
    paths = pd.read_csv(HF / "dataset_paths.csv", sep=";")
    if not (urls.actions == paths.actions).all():
        raise RuntimeError("dataset.csv and dataset_paths.csv rows are not aligned")
    labels = [ast.literal_eval(s) for s in urls.actions]  # Python-literal lists
    table = pd.DataFrame(
        {
            "clip_id": paths.urls,
            "game_id": urls.urls.str.extract(r"GameID=(\d{10})")[0],
            "event_id": urls.urls.str.extract(r"GameEventID=(\d+)")[0].astype(int),
            "actions": [[e["action"] for e in lab] for lab in labels],
            # presence only: True when the entry's result field is not None (value never kept)
            "shot_result_present": [
                [e.get("result") is not None for e in lab if e["action"] in SHOT_ACTIONS]
                for lab in labels
            ],
            "jerseys": [[e["player"] for e in lab] for lab in labels],
            "colors": [[e["color"] for e in lab] for lab in labels],
        }
    )
    del labels
    table["n_shots"] = [sum(a in SHOT_ACTIONS for a in acts) for acts in table.actions]
    return table


def sample(table: pd.DataFrame) -> list[str]:
    """Ten shot clips drawn with seed 42 from the sorted shot-clip IDs."""
    shots = table.loc[table.n_shots > 0]
    ids = sorted(shots.clip_id)
    return sorted(np.random.default_rng(42).choice(ids, 10, replace=False).tolist())


def download(clip_id: str) -> tuple[Path, float]:
    """One clip from the pinned HF revision. Network errors: wait and retry the same clip."""
    from huggingface_hub import hf_hub_download

    for attempt in range(20):
        t0 = time.perf_counter()
        try:
            path = hf_hub_download(
                HF_REPO, clip_id, repo_type="dataset", revision=HF_REVISION, local_dir=CLIPS
            )
            return Path(path), time.perf_counter() - t0
        except Exception as error:  # network: retry, never a data failure
            print("network retry", clip_id, attempt, type(error).__name__, error, flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"network retries exhausted for {clip_id}")


def fingerprint(path: Path) -> dict:
    """Size and MD5 of a clip, flagging NBA's placeholder video by hash or size."""
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    placeholder = md5.startswith(nsva.PLACEHOLDER_MD5) or len(data) == PLACEHOLDER_BYTES
    return {"bytes": len(data), "md5": md5, "placeholder": placeholder}


def gate() -> None:
    """Run gates A-C: whole-dataset counts (gate C), download and decode-check ten sampled clips
    (gate A) and link them to 2024-25 shot-chart rows with shot-type and jersey checks (gate B).
    Results go to ``WORK``.
    """
    import cv2

    WORK.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    table = clips()

    # Gate C: whole-dataset counts (presence of result only).
    shot_clips = table.loc[table.n_shots > 0]
    with_result = shot_clips.loc[[all(p) for p in shot_clips.shot_result_present]]
    single = shot_clips.loc[(shot_clips.n_shots == 1) & (shot_clips.actions.str.len() == 1)]
    counts = {
        "clips": len(table),
        "games": int(table.game_id.nunique()),
        "clips_with_shot_action": len(shot_clips),
        "clips_with_shot_action_all_results_present": len(with_result),
        "games_with_shot_clips": int(with_result.game_id.nunique()),
        "shot_entries": int(table.n_shots.sum()),
        "clips_single_label_single_shot": len(single),
        "clips_multi_shot": int((table.n_shots > 1).sum()),
        "regular_season_games": int(table.game_id.drop_duplicates().str.startswith("00224").sum()),
    }
    print(counts, flush=True)
    (WORK / "gate_counts.json").write_text(json.dumps(counts, indent=1))

    # Gate A: 10 clips by seed 42 over sorted shot-clip IDs.
    ids = sample(table)
    chosen = table.set_index("clip_id").loc[ids].reset_index()
    print("games in sample", chosen.game_id.nunique(), flush=True)
    rows = []
    for rec in chosen.itertuples():
        path, t_dl = download(rec.clip_id)
        out = {
            "clip_id": rec.clip_id,
            "game_id": rec.game_id,
            "event_id": rec.event_id,
            "t_download": t_dl,
            **fingerprint(path),
        }
        frames, fps = nsva.read_frames(path)
        out.update(nsva.decode_check(frames, fps))
        if frames:
            png = FRAMES / (rec.clip_id.replace("/", "_").replace(".mp4", "") + "_mid.png")
            cv2.imwrite(str(png), frames[len(frames) // 2])
            out["mid_frame"] = str(png)
        rows.append(out)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
        del frames
    gate_a = pd.DataFrame(rows)
    gate_a.to_csv(WORK / "gate_a.csv", index=False)

    # Gate B: link each clip's (game ID, event ID) to a 2024-25 shot-chart FGA row.
    charts = []
    for game in sorted(chosen.game_id.unique()):
        try:
            charts.append(nsva.game_chart(game))
        except Exception as error:
            print("chart failed", game, type(error).__name__, error, flush=True)
    chart = pd.concat(charts, ignore_index=True)
    chart["event_id"] = chart.GAME_EVENT_ID.astype(int)
    keys = ["GAME_ID", "event_id"]
    if chart.duplicated(keys).any():
        raise RuntimeError("shot chart has duplicate (game, event) keys")
    # Link 1: the clip's own GameEventID is an FGA row. Link 2 (fallback): the clip is anchored
    # on a later event (e.g. the rebound in a [Shot, Rebound] clip), so take the nearest earlier
    # FGA in the same game; it must then pass the shot-type and jersey checks below.
    chart_events = {g: sorted(c.event_id) for g, c in chart.groupby("GAME_ID")}
    link_event, method = [], []
    for r in chosen.itertuples():
        evs = chart_events.get(r.game_id, [])
        if r.event_id in evs:
            link_event.append(r.event_id)
            method.append("event_id")
        elif any(e < r.event_id for e in evs):
            link_event.append(max(e for e in evs if e < r.event_id))
            method.append("previous_fga")
        else:
            link_event.append(-1)
            method.append("none")
    chosen = chosen.assign(link_event=link_event, link_method=method)
    if chosen.duplicated(["game_id", "link_event"]).any():
        raise RuntimeError("two clips link to the same shot")
    link = chosen[
        [
            "clip_id",
            "game_id",
            "event_id",
            "link_event",
            "link_method",
            "actions",
            "jerseys",
            "colors",
        ]
    ].merge(
        chart[
            [
                *keys,
                "PLAYER_ID",
                "PLAYER_NAME",
                "TEAM_ID",
                "PERIOD",
                "MINUTES_REMAINING",
                "SECONDS_REMAINING",
                "SHOT_TYPE",
                "SHOT_DISTANCE",
                "LOC_X",
                "LOC_Y",
                "SHOT_ZONE_BASIC",
                "ACTION_TYPE",
            ]
        ].rename(columns={"event_id": "chart_event"}),
        left_on=["game_id", "link_event"],
        right_on=["GAME_ID", "chart_event"],
        how="left",
        validate="one_to_one",
    )
    link["matched"] = link.PLAYER_ID.notna()

    # Consistency check with the action label only: 2PT/3PT vs the chart's SHOT_TYPE.
    def type_agrees(r):
        if not r.matched:
            return None
        want = "3PT Field Goal" if "3PT Shot" in r.actions else "2PT Field Goal"
        return (
            r.SHOT_TYPE == want
            if len({a for a in r.actions if a in SHOT_ACTIONS}) == 1
            else r.SHOT_TYPE in ("2PT Field Goal", "3PT Field Goal")
        )

    link["shot_type_agrees"] = link.apply(type_agrees, axis=1)
    link["jersey_check"] = jersey_check(link)
    link.drop(columns=["GAME_ID", "chart_event"]).to_csv(WORK / "gate_b.csv", index=False)
    print(
        link[
            [
                "clip_id",
                "event_id",
                "link_event",
                "link_method",
                "matched",
                "shot_type_agrees",
                "jersey_check",
                "PERIOD",
                "MINUTES_REMAINING",
                "SECONDS_REMAINING",
                "SHOT_TYPE",
            ]
        ].to_string(),
        flush=True,
    )


def jersey_check(link: pd.DataFrame) -> list:
    """Does the chart shooter's jersey number appear among the clip's labelled shot jerseys?"""
    from nba_api.stats.endpoints import commonteamroster

    rosters = {}
    out = []
    for r in link.itertuples():
        if not r.matched:
            out.append(None)
            continue
        team = int(r.TEAM_ID)
        if team not in rosters:
            for attempt in range(10):
                try:
                    rosters[team] = commonteamroster.CommonTeamRoster(
                        team_id=team, season="2024-25", timeout=60
                    ).common_team_roster.get_data_frame()
                    break
                except Exception as error:
                    print("roster retry", team, attempt, type(error).__name__, flush=True)
                    time.sleep(10 * (attempt + 1))
            time.sleep(0.6)
        roster = rosters.get(team)
        hit = roster.loc[roster.PLAYER_ID == int(r.PLAYER_ID), "NUM"] if roster is not None else []
        if len(hit) == 0:
            out.append("not_on_final_roster")
            continue
        shot_jerseys = {j for a, j in zip(r.actions, r.jerseys) if a in SHOT_ACTIONS}
        out.append(str(hit.iloc[0]).strip() in {str(j) for j in shot_jerseys})
    return out


def timing() -> None:
    """Download one clip and run yolo11m-pose + yolo11m ball detection on 27 frames (CPU)."""
    gate_a = pd.read_csv(WORK / "gate_a.csv")
    clip_id = gate_a.loc[~gate_a.placeholder].clip_id.iloc[0]
    target = CLIPS / clip_id
    target.unlink(missing_ok=True)  # time a fresh download
    path, t_dl = download(clip_id)
    t0 = time.perf_counter()
    frames, fps = nsva.read_frames(path)
    t_decode = time.perf_counter() - t0
    mid = len(frames) // 2
    window = frames[mid - N_TIMING_FRAMES // 2 : mid - N_TIMING_FRAMES // 2 + N_TIMING_FRAMES]
    t1 = time.perf_counter()
    models = nsva.load_models()
    t_load = time.perf_counter() - t1
    nsva.detect(models, window[0])  # warm-up, not timed
    per = []
    for frame in window:
        t = time.perf_counter()
        nsva.detect(models, frame)
        per.append(time.perf_counter() - t)
    import os
    import platform

    result = {
        "clip_id": clip_id,
        "bytes": path.stat().st_size,
        "frame_size": list(frames[0].shape[:2]),
        "n_frames_clip": len(frames),
        "fps": fps,
        "imgsz": nsva.IMGSZ,
        "t_download_s": t_dl,
        "t_decode_all_frames_s": t_decode,
        "t_model_load_s": t_load,
        "n_frames_timed": len(per),
        "t_pose_ball_27_frames_s": float(sum(per)),
        "t_per_frame_s": float(np.mean(per)),
        "t_per_shot_s": t_dl + t_decode + float(sum(per)),
        "cpu": platform.processor(),
        "cores": os.cpu_count(),
    }
    print(result, flush=True)
    (WORK / "timing.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"gate": gate, "timing": timing}[sys.argv[1]]()
