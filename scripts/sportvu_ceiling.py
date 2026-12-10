"""SportVU ceiling study, as fixed in docs/sportvu_ceiling.md.

    uv run --with py7zr python -m scripts.sportvu_ceiling download   # 80 pinned game archives
    uv run --with py7zr python -m scripts.sportvu_ceiling build      # tracking features per shot
    python -m scripts.sportvu_ceiling dev                            # forward-only CV

Archives and NBA responses go to data/sportvu/ (gitignored); per-game feature tables to
artifacts/sportvu/; summaries to reports/sportvu_ceiling/.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from nba_shots import basketevent as be
from nba_shots.common import write_json
from nba_shots.data import add_player_history
from nba_shots.vision import normalize_recent
from scripts import h1_round4 as r4

REPO = "linouk23/NBA-Player-Movements"
COMMIT = "59b354a6394efd9ec2e6842e1c722dba1128218e"
FOLDER = "data/2016.NBA.Raw.SportVU.Game.Logs"
SEASON = "2015-16"
N_GAMES = 80
RAW = Path("data/sportvu/raw")
NBA = Path("data/sportvu/nba")
TMP = Path("data/sportvu/tmp")
WORK = Path("artifacts/sportvu")
REPORT = Path("reports/sportvu_ceiling")
HOOPS = np.array([[5.25, 25.0], [88.75, 25.0]])
K, FLIGHT_Z, FLIGHT_FT = 2, 9.0, 4.0
POSSESS_FT, GAP, BACK, WIN, SPEED = 3.0, 3, 75, 25, 5
LOW_Z = 2.0
S_ALL = [
    "sv_def_ft",
    "sv_def_min_1s_ft",
    "sv_def_mean_1s_ft",
    "sv_second_def_ft",
    "sv_def_closing_fps",
    "sv_shooter_speed_fps",
    "sv_shooter_move_1s_ft",
    "sv_touch_s3",
    "sv_dribbles3",
    "sv_catch_and_shoot3",
    "sv_release_z_ft",
]
S7 = [
    "sv_touch_s3",
    "sv_dribbles3",
    "sv_catch_and_shoot3",
    "sv_def_min_1s_ft",
    "sv_def_mean_1s_ft",
    "sv_second_def_ft",
    "sv_shooter_move_1s_ft",
]


# ---------------------------------------------------------------- download (no outcomes)


def game_files() -> list[str]:
    """Names of the 636 SportVU game archives at the pinned repository commit."""
    url = f"https://api.github.com/repos/{REPO}/contents/{FOLDER}?ref={COMMIT}"
    names = sorted(x["name"] for x in requests.get(url, timeout=60).json())
    if len(names) != 636:
        raise ValueError(f"expected 636 archives at {COMMIT}, found {len(names)}")
    return names


def chosen_games() -> list[str]:
    """``N_GAMES`` archives drawn with seed 42."""
    names = game_files()
    pick = np.random.default_rng(42).choice(len(names), size=N_GAMES, replace=False)
    return [names[i] for i in sorted(pick)]


def download() -> None:
    """Download the chosen archives into ``RAW`` and record the game list."""
    RAW.mkdir(parents=True, exist_ok=True)
    games = chosen_games()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "games.json").write_text(json.dumps(games, indent=1))
    for i, name in enumerate(games, start=1):
        path = RAW / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{FOLDER}/{name}"
            resp = requests.get(url, timeout=300)
            resp.raise_for_status()
            path.write_bytes(resp.content)
        if i % 10 == 0:
            print(f"{i}/{len(games)}", flush=True)
    print(f"{len(games)} archives in {RAW}")


# ---------------------------------------------------------------- the game-wide timeline


def timeline(game: dict) -> dict[int, dict]:
    """Per period: frames in time order (game clock descending), deduplicated by clock."""
    seen: dict[tuple[int, float], list] = {}
    for event in game["events"]:
        for m in event["moments"]:
            key = (int(m[0]), round(float(m[2]), 2))
            if key not in seen and len(m[5]) >= 11 and m[5][0][0] == -1:
                seen[key] = m[5]
    out = {}
    for period in sorted({p for p, _ in seen}):
        clocks = sorted((c for p, c in seen if p == period), reverse=True)
        frames = [seen[(period, c)] for c in clocks]
        ball = np.array([f[0][2:5] for f in frames], dtype=float)
        ids = sorted({row[1] for f in frames for row in f[1:]})
        index = {pid: j for j, pid in enumerate(ids)}
        xy = np.full((len(frames), len(ids), 2), np.nan)
        team = {}
        for t, f in enumerate(frames):
            for row in f[1:]:
                xy[t, index[row[1]]] = row[2:4]
                team[row[1]] = row[0]
        out[period] = {
            "clock": np.array(clocks),
            "ball": ball,
            "xy": xy,
            "index": index,
            "team": team,
        }
    return out


def release(tl: dict, shooter: int, chart_t: float) -> int | None:
    """The addendum's rule: last near-shooter frame before the first flight frame in [T+6, T-3]."""
    clock, ball = tl["clock"], tl["ball"]
    s = tl["xy"][:, tl["index"][shooter]]
    dist = np.hypot(*(ball[:, :2] - s).T)
    for f in np.flatnonzero((clock <= chart_t + 6) & (clock >= chart_t - 3)):
        if f + K >= len(clock) or not np.isfinite(s[f]).all():
            continue
        if ball[f, 2] < FLIGHT_Z or not dist[f] >= FLIGHT_FT:
            continue
        hoop = HOOPS[np.argmin(np.hypot(*(HOOPS - s[f]).T))]
        if not np.hypot(*(ball[f + K, :2] - hoop)) < np.hypot(*(ball[f, :2] - hoop)):
            continue
        near = [t for t in range(max(0, f - 10), f) if dist[t] <= POSSESS_FT]
        return near[-1] if near else None
    return None


def features(tl: dict, shooter: int, r: int) -> dict:
    """The plan's eleven features from frames <= r of the timeline."""
    out = {name: np.nan for name in S_ALL}
    xy, ball = tl["xy"][: r + 1], tl["ball"][: r + 1]
    j = tl["index"][shooter]
    s = xy[:, j]
    shooter_team = tl["team"][shooter]
    opp = [tl["index"][p] for p, team in tl["team"].items() if team != shooter_team]

    def dists(t: int) -> np.ndarray:
        d = np.hypot(*(xy[t, opp] - s[t]).T)
        return np.sort(d[np.isfinite(d)])

    at_r = dists(r)
    if len(at_r):
        out["sv_def_ft"] = float(at_r[0])
    if len(at_r) >= 2:
        out["sv_second_def_ft"] = float(at_r[1])
    nearest = [d[0] for t in range(max(0, r - WIN), r + 1) if len(d := dists(t))]
    if nearest:
        out["sv_def_min_1s_ft"] = float(min(nearest))
        out["sv_def_mean_1s_ft"] = float(np.mean(nearest))
    if r - SPEED >= 0 and len(at_r) and len(d5 := dists(r - SPEED)):
        out["sv_def_closing_fps"] = float((d5[0] - at_r[0]) * be.FPS / SPEED)
        out["sv_shooter_speed_fps"] = float(np.hypot(*(s[r] - s[r - SPEED])) * be.FPS / SPEED)
    if r - WIN >= 0:
        out["sv_shooter_move_1s_ft"] = float(np.hypot(*(s[r] - s[r - WIN])))
    held = np.hypot(*(ball[:, :2] - s).T) <= POSSESS_FT
    start, gap = r, 0
    for t in range(r, max(0, r - BACK) - 1, -1):
        if held[t]:
            start, gap = t, 0
        else:
            gap += 1
            if gap > GAP:
                break
    z = ball[start : r + 1, 2]
    minima = [
        i for i in range(1, len(z) - 1) if z[i] < LOW_Z and z[i] <= z[i - 1] and z[i] < z[i + 1]
    ]
    out["sv_touch_s3"] = (r - start) / be.FPS
    out["sv_dribbles3"] = float(len(minima))
    out["sv_catch_and_shoot3"] = float(out["sv_touch_s3"] <= 1.0 and not minima)
    out["sv_release_z_ft"] = float(ball[r, 2])
    return out


# ---------------------------------------------------------------- NBA records (cached)


def nba_records(game_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shot chart and play-by-play for one game, cached as CSV in ``NBA``."""
    from nba_api.stats.endpoints import playbyplayv3, shotchartdetail

    NBA.mkdir(parents=True, exist_ok=True)
    shots_path, plays_path = NBA / f"{game_id}_shots.csv", NBA / f"{game_id}_plays.csv"
    if not shots_path.exists():
        raw = shotchartdetail.ShotChartDetail(
            team_id=0,
            player_id=0,
            game_id_nullable=game_id,
            season_nullable=SEASON,
            context_measure_simple="FGA",
            season_type_all_star="Regular Season",
            timeout=60,
        ).shot_chart_detail.get_data_frame()
        raw.to_csv(shots_path, index=False)
        time.sleep(0.6)
    if not plays_path.exists():
        plays = playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=60).get_data_frames()[0]
        plays[["actionNumber", "isFieldGoal", *be.EVENT_KEY]].to_csv(plays_path, index=False)
        time.sleep(0.6)
    return (
        pd.read_csv(shots_path, dtype={"GAME_ID": str}),
        pd.read_csv(plays_path, dtype={"clock": str}),
    )


def build() -> None:
    """Extract each chosen game once: find every shot's release in the tracking data and compute its
    features; games with empty archives are recorded as excluded.
    """
    import py7zr

    games = json.loads((WORK / "games.json").read_text())
    (WORK / "games").mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(games, start=1):
        out = WORK / "games" / name.replace(".7z", ".parquet")
        if out.exists():
            continue
        shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True)
        with py7zr.SevenZipFile(RAW / name) as z:
            z.extractall(TMP)
        found = list(TMP.glob("*.json"))
        if not found:  # an empty archive in the source repository: no tracking for this game
            skipped = WORK / "skipped_games.json"
            names = json.loads(skipped.read_text()) if skipped.exists() else []
            skipped.write_text(json.dumps(sorted(set(names) | {name}), indent=1))
            print(f"{i}/{len(games)} {name}: empty archive, game excluded", flush=True)
            continue
        (path,) = found
        game = json.loads(path.read_text())
        shutil.rmtree(TMP, ignore_errors=True)
        game_id = game["gameid"]
        raw, _ = nba_records(game_id)
        tl = timeline(game)
        del game
        rows = []
        for shot in raw.itertuples():
            rec = {"game_id": game_id, "game_event_id": str(shot.GAME_EVENT_ID), "status": "ok"}
            period = tl.get(int(shot.PERIOD))
            chart_t = shot.MINUTES_REMAINING * 60 + shot.SECONDS_REMAINING
            if period is None or shot.PLAYER_ID not in period["index"]:
                rec["status"] = "no_tracking"
            elif (r := release(period, int(shot.PLAYER_ID), chart_t)) is None:
                rec["status"] = "release_not_found"
            else:
                s = period["xy"][r, period["index"][int(shot.PLAYER_ID)]]
                hoop = np.min(np.hypot(*(HOOPS - s).T))
                rec.update(
                    release_clock=float(period["clock"][r]),
                    release_minus_chart_s=float(period["clock"][r] - chart_t),
                    hoop_dist_ft=float(hoop),
                    **features(period, int(shot.PLAYER_ID), r),
                )
            rows.append(rec)
        pd.DataFrame(rows).to_parquet(out, index=False)
        print(f"{i}/{len(games)} {name} {game_id}: {len(rows)} shots", flush=True)


# ---------------------------------------------------------------- cohort and CV (outcomes read)


def cohort() -> pd.DataFrame:
    """All tracked shots joined to NBA shot records, with blocked flags and player history added."""
    from nba_api.stats.static import teams

    games = json.loads((WORK / "games.json").read_text())
    skipped = WORK / "skipped_games.json"
    games = [
        g for g in games if g not in (json.loads(skipped.read_text()) if skipped.exists() else [])
    ]
    tables = [pd.read_parquet(WORK / "games" / g.replace(".7z", ".parquet")) for g in games]
    track = pd.concat(tables, ignore_index=True)
    ids = sorted(track["game_id"].unique())
    raw = pd.concat(
        [pd.read_csv(NBA / f"{g}_shots.csv", dtype={"GAME_ID": str}) for g in ids],
        ignore_index=True,
    )
    abbreviations = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
    shots = normalize_recent(raw, SEASON, abbreviations).merge(
        be._chart_columns(raw), on="shot_id", how="left", validate="one_to_one"
    )
    blocked = set()
    for g in ids:
        plays = pd.read_csv(NBA / f"{g}_plays.csv", dtype={"clock": str})
        blocked |= {f"nba:{g}:{a}" for a in be.blocked_events(plays)}
    shots["blocked"] = shots["shot_id"].isin(blocked)
    shots = add_player_history(shots)
    track["shot_id"] = "nba:" + track["game_id"] + ":" + track["game_event_id"]
    shots = shots.merge(
        track.drop(columns=["game_id", "game_event_id"]),
        on="shot_id",
        how="left",
        validate="one_to_one",
    )
    return shots


def dev() -> None:
    """Development CV on jump shots: check the release detection, compare models with and without
    the
    tracking features, and write the comparisons and summary to ``REPORT``.
    """
    from scipy.stats import spearmanr

    REPORT.mkdir(parents=True, exist_ok=True)
    allshots = cohort()
    pool = allshots.loc[allshots["shot_family"].eq("jump") & ~allshots["blocked"]].copy()
    pool = pool.assign(split="cv").reset_index(drop=True)
    pool["fold"] = r4.models.date_folds(pool, r4.FOLDS)
    found = pool["status"].eq("ok")
    checks = {
        "games": int(pool["game_id"].nunique()),
        "jump_shots": len(pool),
        "date_min": pool["game_date"].min(),
        "date_max": pool["game_date"].max(),
        "make_rate": float(pool["y_true"].mean()),
        "status_counts": pool["status"].value_counts().to_dict(),
        "found_rate_by_outcome": pool.groupby("y_true")["status"]
        .apply(lambda s: float(s.eq("ok").mean()))
        .to_dict(),
        "make_rate_found": float(pool.loc[found, "y_true"].mean()),
        "make_rate_not_found": float(pool.loc[~found, "y_true"].mean()),
        "release_minus_chart_s_by_outcome": pool.loc[found]
        .groupby("y_true")["release_minus_chart_s"]
        .describe()
        .to_dict(orient="index"),
        "hoop_dist_vs_shot_distance_spearman": float(
            spearmanr(pool.loc[found, "hoop_dist_ft"], pool.loc[found, "shot_distance"]).statistic
        ),
        "hoop_dist_minus_shot_distance_median_ft": float(
            (pool.loc[found, "hoop_dist_ft"] - pool.loc[found, "shot_distance"]).median()
        ),
        "feature_summary": pool[S_ALL].describe().to_dict(),
        "make_rate_by_catch_and_shoot": pool.groupby("sv_catch_and_shoot3")["y_true"]
        .agg(["size", "mean"])
        .to_dict(orient="index"),
        "make_rate_by_def_ft_bins": pool.groupby(
            pd.cut(pool["sv_def_ft"], [0, 2, 4, 6, 10, 100]), observed=True
        )["y_true"]
        .agg(["size", "mean"])
        .astype(float)
        .rename(index=str)
        .to_dict(orient="index"),
    }
    print(json.dumps(r4.clean(checks), indent=1, default=str), flush=True)
    r4.allow(S_ALL)
    r4.WORK = WORK
    runs = {
        "B": r4.cv_predictions(pool, "B", None, True),
        "BS": r4.cv_predictions(pool, "BS", S_ALL, True),
        "BS7": r4.cv_predictions(pool, "BS7", S7, True),
        "BS10": r4.cv_predictions(pool, "BS10", [f for f in S_ALL if f != "sv_release_z_ft"], True),
    }
    rows = []
    for label, cand in [
        ("BS - B (primary)", "BS"),
        ("BS7 - B (T3 analogue)", "BS7"),
        ("BS10 - B (no release height; sensitivity)", "BS10"),
    ]:
        c = r4.compare(r4.seed_mean(runs[cand]), r4.seed_mean(runs["B"]))
        seeds = r4.per_seed_gains(runs[cand], runs["B"])
        rows.append(
            {
                "comparison": label,
                **c,
                "seeds_better": sum(g > 0 for g in seeds),
                "gain_per_seed": seeds,
                "brier_candidate": r4._brier(runs[cand]),
                "brier_baseline": r4._brier(runs["B"]),
            }
        )
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    pd.DataFrame(rows).to_csv(REPORT / "comparisons.csv", index=False)
    write_json(
        REPORT / "summary.json",
        r4.clean(
            {
                "protocol": "docs/sportvu_ceiling.md",
                "data_commit": COMMIT,
                "seeds": r4.SEEDS,
                "checks": checks,
                "comparisons": rows,
                "basketevent_reference": {
                    "b_plus_t3_minus_b_dev": -0.00143,
                    "b_plus_t3_minus_b_test": -0.00172,
                    "h1_frozen_test": -0.00067,
                },
            }
        ),
    )


if __name__ == "__main__":
    {"download": download, "build": build, "dev": dev}[sys.argv[1]]()
