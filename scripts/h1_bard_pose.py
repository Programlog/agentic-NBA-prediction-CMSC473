"""BARD (2024-25) held-out pose study, exploratory and time-boxed. Plan: docs/h1_bard_pose.md.

    python scripts/h1_bard_pose.py cohort    # stage 1: link, exclusions, split, ordered shot list

Stage 1 reads no outcome:
- BARD: only the clip URL's GameID / GameEventID and the HF path are parsed. The `actions` labels
  (result, players, actions) and the URL's `title` text are never parsed or used.
- Shot charts (59 games and the whole league) and play-by-play: outcome columns are split into
  data/bard/sealed/ on arrival and never read by this command.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/bard")
HF = ROOT / "hf"
NBA = ROOT / "nba"
SEALED = ROOT / "sealed"
WORK = Path("artifacts/bard_pose")
OUT = Path("reports/h1_bard_pose")
SEASON = "2024-25"
CHART_OUTCOMES = ["SHOT_MADE_FLAG", "EVENT_TYPE"]
PBP_BLIND = ["gameId", "actionId", "actionNumber", "period", "clock", "teamId", "personId"]
PBP_BLIND += ["isFieldGoal"]
JUMP_RULE = "Jump Shot|Fadeaway|Pullup|Step Back"  # the NSVA script's ACTION_TYPE rule
FALLBACK_EVENTS = 3  # link to a clip on one of the next 3 play-by-play events (same period)
COVER_SECONDS = 12.5  # longest BARD clip: an earlier FGA within 12.5 s can be in the clip
PER_GAME_CAP = 70
TRAIN_FRACTION = 0.7  # earliest ~70% of games by date train (see split_games)
CUP_FINAL = "0062400001"


# ---------------------------------------------------------------- sources (blind)


def bard_clips() -> pd.DataFrame:
    """Clip ID (HF path), game ID, event ID. Labels and URL titles are never parsed."""
    urls = pd.read_csv(HF / "dataset.csv", sep=";", usecols=["urls"])
    paths = pd.read_csv(HF / "dataset_paths.csv", sep=";", usecols=["urls"])
    table = pd.DataFrame(
        {
            "clip_id": paths.urls,
            "game_id": urls.urls.str.extract(r"GameID=(\d{10})")[0],
            "anchor_event": urls.urls.str.extract(r"GameEventID=(\d+)")[0].astype(int),
        }
    )
    folder_game = table.clip_id.str.extract(r"-(\d{10})/")[0]
    if len(urls) != len(paths) or not folder_game.eq(table.game_id).all():
        raise RuntimeError("dataset.csv and dataset_paths.csv are not row-aligned")
    if table.duplicated(["game_id", "anchor_event"]).any():
        raise RuntimeError("two BARD clips share a (game, event) anchor")
    return table


def _retry(call, what: str):
    for attempt in range(20):
        try:
            return call()
        except Exception as error:  # network: wait and retry the same request
            print("retry", what, attempt, type(error).__name__, flush=True)
            time.sleep(min(60, 10 * (attempt + 1)))
    raise RuntimeError(f"retries exhausted for {what}")


def league_chart() -> pd.DataFrame:
    """Every 2024-25 regular-season FGA (whole league), outcome columns sealed on arrival."""
    from nba_api.stats.endpoints import shotchartdetail

    blind = NBA / "league_shots_blind.parquet"
    if not blind.exists():
        NBA.mkdir(parents=True, exist_ok=True)
        SEALED.mkdir(parents=True, exist_ok=True)
        # The endpoint caps a response near 100k rows, so fetch one calendar month at a time.
        parts = []
        for start in pd.date_range("2024-10-01", "2025-04-01", freq="MS"):
            end = start + pd.offsets.MonthEnd(0)
            part = _retry(
                lambda s=start, e=end: shotchartdetail.ShotChartDetail(
                    team_id=0,
                    player_id=0,
                    season_nullable=SEASON,
                    context_measure_simple="FGA",
                    season_type_all_star="Regular Season",
                    date_from_nullable=s.strftime("%m/%d/%Y"),
                    date_to_nullable=e.strftime("%m/%d/%Y"),
                    timeout=180,
                ).shot_chart_detail.get_data_frame(),
                f"league chart {start:%Y-%m}",
            )
            print("league chart", f"{start:%Y-%m}", len(part), flush=True)
            if len(part) >= 90_000:
                raise RuntimeError("a monthly chunk is near the row cap")
            parts.append(part)
            time.sleep(1)
        raw = pd.concat(parts, ignore_index=True)
        raw["GAME_ID"] = raw.GAME_ID.astype(str).str.zfill(10)
        raw["shot_id"] = "nba:" + raw.GAME_ID + ":" + raw.GAME_EVENT_ID.astype(str)
        raw[["shot_id", *CHART_OUTCOMES]].to_parquet(
            SEALED / "league_outcomes.parquet", index=False
        )
        raw.drop(columns=CHART_OUTCOMES).to_parquet(blind, index=False)
    shots = pd.read_parquet(blind)
    if set(CHART_OUTCOMES) & set(shots):
        raise RuntimeError("blind shot chart carries outcome columns")
    if shots.shot_id.duplicated().any():
        raise RuntimeError("duplicate shot IDs in the league chart")
    return shots


def game_plays(game_id: str) -> pd.DataFrame:
    """One game's play-by-play (v3): order, period, clock, team, player. Everything else sealed."""
    from nba_api.stats.endpoints import playbyplayv3

    blind = NBA / f"{game_id}_plays_blind.parquet"
    if not blind.exists():
        raw = _retry(
            lambda: playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=60).get_data_frames()[0],
            f"plays {game_id}",
        )
        raw.to_parquet(SEALED / f"{game_id}_plays_full.parquet", index=False)
        raw[PBP_BLIND].to_parquet(blind, index=False)
        time.sleep(0.6)
    plays = pd.read_parquet(blind)
    if set(plays) != set(PBP_BLIND):
        raise RuntimeError("blind play-by-play carries extra columns")
    return plays


def clock_seconds(clock: pd.Series) -> pd.Series:
    """'PT06M11.00S' -> 371.0 seconds remaining in the period."""
    parts = clock.str.extract(r"PT(\d+)M([\d.]+)S")
    return parts[0].astype(float) * 60 + parts[1].astype(float)


# ---------------------------------------------------------------- linking and exclusions


def link_game(shots: pd.DataFrame, plays: pd.DataFrame, clips: pd.DataFrame) -> pd.DataFrame:
    """One rule for every FGA of one game: direct event match, else the first of the next 3
    play-by-play events (same period) that anchors a BARD clip. Then coverage."""
    plays = plays.sort_values("actionId")
    order = plays.drop_duplicates("actionNumber")[["actionNumber", "period", "clock"]]
    order = order.assign(t=clock_seconds(order.clock)).reset_index(drop=True)
    position = dict(zip(order.actionNumber, order.index))
    anchors = set(clips.anchor_event)
    clip_of = dict(zip(clips.anchor_event, clips.clip_id))

    rows = []
    for s in shots.itertuples():
        e = int(s.GAME_EVENT_ID)
        rec = {"shot_id": s.shot_id, "anchor_event": None, "link": "none", "link_steps": None}
        if e in anchors:
            rec.update(anchor_event=e, link="direct", link_steps=0)
        elif e not in position:
            rec["link"] = "not_in_pbp"
        else:
            i = position[e]
            for k in range(1, FALLBACK_EVENTS + 1):
                if i + k >= len(order) or order.period[i + k] != s.PERIOD:
                    break
                nxt = int(order.actionNumber[i + k])
                if nxt in anchors:
                    rec.update(anchor_event=nxt, link="next_event", link_steps=k)
                    break
        rec["clip_id"] = clip_of.get(rec["anchor_event"])
        rows.append(rec)
    out = shots.merge(pd.DataFrame(rows), on="shot_id", validate="one_to_one")

    # Coverage (decision of 2026-12-03): only an FGA *before* the target shot can be picked up by
    # the first-candidate release rule, so a linked clip is excluded when another FGA (either
    # team) in the same period comes earlier in play-by-play order and at most COVER_SECONDS of
    # game clock before the shot. FGAs after the shot do not exclude it.
    t_shot = 60.0 * out.MINUTES_REMAINING + out.SECONDS_REMAINING
    pos = out.GAME_EVENT_ID.map(lambda v: position.get(int(v), -1))
    covered = []
    for idx, s in out.iterrows():
        if s.clip_id is None or pd.isna(s.clip_id):
            covered.append(None)
            continue
        before = out.PERIOD.eq(s.PERIOD) & (pos < pos[idx]) & out.shot_id.ne(s.shot_id)
        gap = t_shot[before] - t_shot[idx]  # clock counts down: earlier shots have more left
        covered.append(bool(((gap >= 0) & (gap <= COVER_SECONDS)).any()))
    out["covers_earlier_fga"] = covered
    out["jump"] = out.ACTION_TYPE.str.contains(JUMP_RULE)
    return out


def split_games(chart: pd.DataFrame) -> dict[str, str]:
    """Earliest dates train, the rest test; a date is never split. The boundary is the date
    whose cumulative game count is closest to 70% of the games (ties: fewer train games)."""
    dates = chart.groupby("GAME_ID").GAME_DATE.first()
    counts = dates.value_counts().sort_index().cumsum()
    target = TRAIN_FRACTION * len(dates)
    last = min(counts.index, key=lambda d: (abs(counts[d] - target), counts[d]))
    return {g: ("train" if d <= last else "test") for g, d in dates.items()}


def processing_order(eligible: pd.DataFrame) -> pd.DataFrame:
    """Seed-42 shuffle of the sorted eligible shot IDs; each game keeps its first 70."""
    ids = sorted(eligible.shot_id)
    perm = np.random.default_rng(42).permutation(len(ids))
    shuffled = eligible.set_index("shot_id").loc[[ids[i] for i in perm]].reset_index()
    rank = shuffled.groupby("GAME_ID").cumcount()
    kept = shuffled.loc[rank < PER_GAME_CAP].reset_index(drop=True)
    return kept.assign(seq=np.arange(len(kept)))


def cohort() -> None:
    """Link BARD regular-season clips to NBA shot-chart rows, split by date, and save."""
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    clips = bard_clips()
    games = sorted(g for g in clips.game_id.unique() if g.startswith("00224"))
    if CUP_FINAL in games or len(games) != 59:
        raise RuntimeError(f"expected 59 regular-season games, got {len(games)}")
    league = league_chart()
    chart = league.loc[league.GAME_ID.isin(games)].copy()
    missing = sorted(set(games) - set(chart.GAME_ID))
    if missing:
        raise RuntimeError(f"league chart lacks BARD games {missing}")
    # Cross-check against the per-game charts cached by the feasibility gate.
    for path in sorted(NBA.glob("00224*_shots_blind.parquet")):
        game = path.name[:10]
        per_game = set(pd.read_parquet(path).shot_id)
        if per_game != set(chart.loc[chart.GAME_ID.eq(game), "shot_id"]):
            raise RuntimeError(f"league and per-game charts disagree for {game}")

    linked = []
    for game in games:
        plays = game_plays(game)
        linked.append(
            link_game(
                chart.loc[chart.GAME_ID.eq(game)],
                plays,
                clips.loc[clips.game_id.eq(game)],
            )
        )
        print(game, "linked", flush=True)
    table = pd.concat(linked, ignore_index=True)
    fga_rows = 0
    for game in games:  # every chart FGA must be a field-goal row in the play-by-play
        plays = game_plays(game)
        fg = set(plays.loc[plays.isFieldGoal.eq(1), "actionNumber"].astype(int))
        ev = set(table.loc[table.GAME_ID.eq(game), "GAME_EVENT_ID"].astype(int))
        fga_rows += len(ev & fg)
    split = split_games(chart)
    table["split"] = table.GAME_ID.map(split)
    table["game_date"] = pd.to_datetime(table.GAME_DATE, format="%Y%m%d").dt.strftime("%Y-%m-%d")

    linked_mask = table.clip_id.notna()
    eligible_all = table.loc[linked_mask & table.covers_earlier_fga.eq(False)]
    eligible_jump = eligible_all.loc[eligible_all.jump]
    order_jump = processing_order(eligible_jump)
    # Secondary (all shots): non-jump eligible shots, same shuffle and cap rule, appended after
    # the whole jump list; processed only if the time budget is not used up by jump shots.
    rest = processing_order(eligible_all.loc[~eligible_all.jump])
    rest = rest.assign(seq=rest.seq + len(order_jump))
    order = pd.concat([order_jump, rest], ignore_index=True)
    keep = ["seq", "shot_id", "GAME_ID", "game_date", "split", "jump", "clip_id", "link"]
    order = order[keep].rename(columns={"GAME_ID": "game_id"})
    order.to_csv(OUT / "order.csv", index=False)

    link_cols = ["shot_id", "GAME_ID", "split", "jump", "link", "link_steps", "anchor_event"]
    table[[*link_cols, "clip_id", "covers_earlier_fga"]].to_csv(OUT / "link_table.csv", index=False)
    by_split_games = pd.Series(split).value_counts().to_dict()
    train_dates = table.loc[table.split.eq("train"), "game_date"]
    test_dates = table.loc[table.split.eq("test"), "game_date"]
    summary = {
        "bard_clips": len(clips),
        "regular_season_games": len(games),
        "games_by_split": by_split_games,
        "train_dates": [train_dates.min(), train_dates.max()],
        "test_dates": [test_dates.min(), test_dates.max()],
        "league_fga": len(league),
        "league_games": int(league.GAME_ID.nunique()),
        "bard_game_fga": len(table),
        "fga_found_as_pbp_field_goal": fga_rows,
        "link_counts": table.link.value_counts().to_dict(),
        "link_rate": float(linked_mask.mean()),
        "link_steps_fallback": table.link_steps.value_counts().sort_index().to_dict(),
        "clips_linked_to_two_or_more_shots": int(
            table.loc[linked_mask].clip_id.duplicated(keep=False).sum()
        ),
        "linked_with_earlier_fga_in_window": int(table.covers_earlier_fga.eq(True).sum()),
        "eligible_all": len(eligible_all),
        "eligible_jump": len(eligible_jump),
        "jump_share_of_linked": float(table.loc[linked_mask].jump.mean()),
        "order_jump": len(order_jump),
        "order_jump_by_split": order_jump.split.value_counts().to_dict(),
        "order_nonjump": len(rest),
        "eligible_jump_per_game": eligible_jump.groupby("GAME_ID").size().describe().to_dict(),
    }
    (OUT / "cohort_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


def cup_final_linked() -> pd.DataFrame:
    """Every Cup final FGA, linked and coverage-flagged with the cohort's rules (jump rule from
    the play-by-play subType, since the regular-season shot chart has no Cup final)."""
    plays = pd.read_parquet(NBA / f"{CUP_FINAL}_plays_blind_subtype.parquet")
    fga = plays.loc[plays.isFieldGoal.eq(1)].drop_duplicates("actionNumber")
    t = clock_seconds(fga.clock)
    shots = pd.DataFrame(
        {
            "shot_id": "nba:" + CUP_FINAL + ":" + fga.actionNumber.astype(str),
            "GAME_EVENT_ID": fga.actionNumber.astype(int),
            "PERIOD": fga.period,
            "MINUTES_REMAINING": (t // 60).astype(int),
            "SECONDS_REMAINING": (t % 60).astype(int),
            "ACTION_TYPE": fga.subType.astype(str),
            "PLAYER_ID": fga.personId,
            "TEAM_ID": fga.teamId,
        }
    )
    clips = bard_clips()
    return link_game(shots, plays[PBP_BLIND], clips.loc[clips.game_id.eq(CUP_FINAL)])


def validation_set() -> None:
    """25 release-validation clips from the NBA Cup final (not in the cohort), chosen with the
    cohort's own rules: link, earlier-FGA coverage, jump rule (play-by-play subType, since the
    regular-season shot chart has no Cup final), then seed 42 over the sorted shot IDs."""
    linked = cup_final_linked()
    shots = linked
    ok = linked.loc[linked.clip_id.notna() & ~linked.covers_earlier_fga.astype(bool)]
    jump = ok.loc[ok.jump]
    ids = sorted(jump.shot_id)
    chosen = sorted(np.random.default_rng(42).choice(ids, 25, replace=False).tolist())
    out = jump.set_index("shot_id").loc[chosen].reset_index()
    out = out.assign(seq=np.arange(len(out)), game_id=CUP_FINAL)
    out[["seq", "shot_id", "game_id", "clip_id", "link"]].to_csv(
        OUT / "validation_clips.csv", index=False
    )
    print(
        {
            "cup_final_fga": len(shots),
            "linked": int(linked.clip_id.notna().sum()),
            "eligible": len(ok),
            "eligible_jump": len(jump),
            "chosen": len(out),
        }
    )


WASB_SEED, WASB_N, WASB_MIN_GAMES = 7, 25, 8


def wasb_validation_set() -> None:
    """25 fresh clips for the WASB ball-detector validation (owner's rule of 2026-12-03), chosen
    without labels and outside the cohort:
    - pool A: regular-season shot-chart jump shots (ACTION_TYPE rule) whose linked clip was
      excluded by the earlier-FGA coverage rule;
    - pool B: linked Cup final jump shots (subType rule) not among the 25 earlier validation picks.
    A clip is dropped from both pools when it is linked to any eligible cohort shot, to any of the
    25 earlier validation shots, or to two or more FGAs (the target would be ambiguous).
    Then default_rng(7).choice of 25 over the sorted shot IDs; at least 8 games required."""
    table = pd.read_csv(OUT / "link_table.csv", dtype={"GAME_ID": str})
    linked = table.loc[table.clip_id.notna()]
    eligible = linked.loc[linked.covers_earlier_fga.eq(False)]
    previous = pd.read_csv(OUT / "validation_clips.csv")
    cup = cup_final_linked()
    cup = cup.loc[cup.clip_id.notna()].assign(GAME_ID=CUP_FINAL)
    clip_counts = pd.concat([linked.clip_id, cup.clip_id]).value_counts()
    banned = set(eligible.clip_id) | set(previous.clip_id) | set(clip_counts[clip_counts > 1].index)

    pool_a = linked.loc[linked.covers_earlier_fga.eq(True) & linked.jump].assign(pool="A")
    pool_b = cup.loc[cup.jump & ~cup.shot_id.isin(previous.shot_id)].assign(pool="B")
    cols = ["shot_id", "GAME_ID", "clip_id", "link", "pool"]
    pool = pd.concat([pool_a[cols], pool_b[cols]], ignore_index=True)
    pool = pool.loc[~pool.clip_id.isin(banned)]
    if pool.shot_id.isin(eligible.shot_id).any() or pool.shot_id.isin(previous.shot_id).any():
        raise RuntimeError("validation pool overlaps the cohort or the earlier validation list")
    ids = sorted(pool.shot_id)
    chosen = sorted(np.random.default_rng(WASB_SEED).choice(ids, WASB_N, replace=False).tolist())
    out = pool.set_index("shot_id").loc[chosen].reset_index()
    if out.GAME_ID.nunique() < WASB_MIN_GAMES:
        raise RuntimeError(f"only {out.GAME_ID.nunique()} games; the rule needs {WASB_MIN_GAMES}")

    # Marking context (no outcome): who shoots, when. Pool A from the blind league chart; pool B
    # from the blind Cup final play-by-play (player ID only).
    chart = pd.read_parquet(NBA / "league_shots_blind.parquet").set_index("shot_id")
    cup = cup.set_index("shot_id")
    context = []
    for s in out.itertuples():
        if s.pool == "A":
            c = chart.loc[s.shot_id]
            context.append(
                (c.PLAYER_NAME, c.TEAM_NAME, c.PERIOD, c.MINUTES_REMAINING, c.SECONDS_REMAINING)
            )
        else:
            c = cup.loc[s.shot_id]
            context.append(
                (
                    f"personId {c.PLAYER_ID}",
                    f"teamId {c.TEAM_ID}",
                    c.PERIOD,
                    c.MINUTES_REMAINING,
                    c.SECONDS_REMAINING,
                )
            )
    ctx = pd.DataFrame(context, columns=["shooter", "team", "period", "min_left", "sec_left"])
    out = pd.concat([out, ctx], axis=1)
    out = out.rename(columns={"GAME_ID": "game_id"}).assign(seq=np.arange(len(out)))
    out["clock"] = (
        out.min_left.astype(int).astype(str) + ":" + out.sec_left.astype(int).map("{:02d}".format)
    )
    keep = ["seq", "shot_id", "game_id", "clip_id", "link", "pool", "shooter", "team", "period"]
    out[[*keep, "clock"]].to_csv(OUT / "wasb_validation_clips.csv", index=False)
    print(
        {
            "pool_a_jump_coverage_excluded": len(pool_a),
            "pool_b_cup_final_jump_untouched": len(pool_b),
            "banned_clips": len(banned),
            "pool_after_clip_bans": len(pool),
            "pool_by_source": pool.pool.value_counts().to_dict(),
            "chosen": len(out),
            "chosen_by_source": out.pool.value_counts().to_dict(),
            "games": int(out.game_id.nunique()),
        }
    )


def wasb_validation_targets() -> None:
    """Owner's change of 2026-12-03 (before any validation output): each listed clip's target is
    the FIRST FGA in the clip, i.e. the earliest of the earlier FGAs that made the coverage rule
    exclude the listed shot (same period, earlier in play-by-play order, at most COVER_SECONDS of
    game clock before it; either team). Same rule as link_game; shot chart only, no outcomes."""
    clips = pd.read_csv(OUT / "wasb_validation_clips.csv", dtype={"game_id": str})
    if not clips.shot_id.str.startswith("nba:00224").all():
        raise RuntimeError("targets are defined for regular-season (shot-chart) clips only")
    chart = pd.read_parquet(NBA / "league_shots_blind.parquet")
    rows = []
    for s in clips.itertuples():
        game = chart.loc[chart.GAME_ID.eq(s.game_id)].copy()
        plays = game_plays(s.game_id).sort_values("actionId")
        order = plays.drop_duplicates("actionNumber").reset_index(drop=True)
        position = dict(zip(order.actionNumber, order.index))
        game["pos"] = game.GAME_EVENT_ID.map(lambda v: position.get(int(v), -1))
        game["t"] = 60.0 * game.MINUTES_REMAINING + game.SECONDS_REMAINING
        me = game.set_index("shot_id").loc[s.shot_id]
        gap = game.t - me.t  # clock counts down: earlier shots have more time left
        earlier = game.loc[
            game.PERIOD.eq(me.PERIOD)
            & game.pos.lt(me.pos)
            & game.shot_id.ne(s.shot_id)
            & gap.ge(0)
            & gap.le(COVER_SECONDS)
        ].sort_values("pos")
        if earlier.empty:
            raise RuntimeError(f"{s.shot_id} has no earlier FGA; it should not be in the list")
        t = earlier.iloc[0]
        rows.append(
            {
                "seq": s.seq,
                "shot_id": s.shot_id,
                "n_earlier_fga": len(earlier),
                "target_shot_id": t.shot_id,
                "target_shooter": t.PLAYER_NAME,
                "target_team": t.TEAM_NAME,
                "target_period": int(t.PERIOD),
                "target_clock": f"{int(t.MINUTES_REMAINING)}:{int(t.SECONDS_REMAINING):02d}",
                "target_action_type": t.ACTION_TYPE,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "wasb_validation_targets.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    {
        "cohort": cohort,
        "validation": validation_set,
        "wasb_validation": wasb_validation_set,
        "wasb_targets": wasb_validation_targets,
    }[sys.argv[1]]()
