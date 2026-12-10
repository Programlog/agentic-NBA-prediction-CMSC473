"""SportVU ceiling, part 2, as fixed in docs/sportvu_ceiling_2.md.

The frozen part-1 pipeline (scripts/sportvu_ceiling.py: timeline, release rule, features, NBA
records, D0 baseline, forward-only CV) run on games part 1 never drew.

    uv run --with py7zr python -m scripts.sportvu_ceiling_2 select N   # seed-42 order, first N
    uv run --with py7zr python -m scripts.sportvu_ceiling_2 build [LIMIT]  # download+process
    python -m scripts.sportvu_ceiling_2 confirm     # A, B and E
    python -m scripts.sportvu_ceiling_2 ablate      # C
    python -m scripts.sportvu_ceiling_2 curve       # D

`download` fetches the selected archives without processing them (optional; `build` downloads
each archive itself and deletes it with its JSON once the game's shots are processed, because
the disk cannot hold all archives at once).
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

from scripts import sportvu_ceiling as sv

RAW = Path("data/sportvu2/raw")
TMP = Path("data/sportvu2/tmp")
WORK = Path("artifacts/sportvu2")
REPORT = Path("reports/sportvu_ceiling_2")
PART1_GAMES = Path("artifacts/sportvu/games.json")


# ---------------------------------------------------------------- selection (no outcomes)


def fresh_order(names: list[str], part1: list[str]) -> list[str]:
    """Games part 1 did not draw, in a seed-42 shuffle of their sorted file names."""
    remaining = sorted(set(names) - set(part1))
    perm = np.random.default_rng(42).permutation(len(remaining))
    return [remaining[i] for i in perm]


def select(n: int) -> None:
    """Order the games not used in part 1 by a fresh seeded draw and select the first ``n``.

    Raises ValueError if part 1's recorded games differ from its seed-42 draw.
    """
    names = sv.game_files()
    part1 = sv.chosen_games()
    if PART1_GAMES.exists() and json.loads(PART1_GAMES.read_text()) != part1:
        raise ValueError("part 1's recorded games differ from its seed-42 draw")
    order = fresh_order(names, part1)
    assert not set(order) & set(part1) and len(order) == len(names) - len(part1)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "order.json").write_text(json.dumps(order, indent=1))
    (WORK / "part1_excluded.json").write_text(json.dumps(part1, indent=1))
    (WORK / "games.json").write_text(json.dumps(order[:n], indent=1))
    print(f"{len(order)} fresh games in order; first {n} selected; {len(part1)} excluded")


# ---------------------------------------------------------------- download and build


class GameFailed(Exception):
    """A real data problem for one game (recorded); never raised for a lost connection."""


def online() -> bool:
    """True if GitHub answers a HEAD request within 15 s."""
    try:
        requests.head("https://github.com", timeout=15)
        return True
    except requests.RequestException:
        return False


def wait_for_network() -> None:
    """Wait 60 s at a time until the connection is back, indefinitely."""
    while True:
        print(f"{time.strftime('%H:%M:%S')} network down; waiting 60 s", flush=True)
        time.sleep(60)
        if online():
            print(f"{time.strftime('%H:%M:%S')} network back", flush=True)
            return


def patient(call, what: str, tries: int = 3):
    """Run call(); a lost connection waits and retries forever, other errors back off 3 times.

    An error while the connection is up (e.g. an NBA API rate limit or a timeout from a blocked
    endpoint) is retried after 60, 120 and 180 s, then raised as GameFailed.
    """
    failures = 0
    while True:
        try:
            return call()
        except Exception as err:
            if not online():
                wait_for_network()
                continue
            failures += 1
            if failures > tries:
                raise GameFailed(f"{what} failed after {tries} retries: {err!r}"[:300]) from err
            print(
                f"  {what}: {type(err).__name__}; retry {failures} in {60 * failures} s", flush=True
            )
            time.sleep(60 * failures)


def fetch(name: str) -> Path:
    """Download one game archive into ``RAW`` (retrying via ``patient``) unless already present."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    if not path.exists():
        url = f"https://raw.githubusercontent.com/{sv.REPO}/{sv.COMMIT}/{sv.FOLDER}/{name}"

        def get() -> bytes:
            resp = requests.get(url, timeout=300)
            resp.raise_for_status()
            return resp.content

        part = path.with_suffix(".part")  # a killed download never looks like a corrupt archive
        part.write_bytes(patient(get, "archive download"))
        part.replace(path)
    return path


def download() -> None:
    """Fetch every selected game archive."""
    games = json.loads((WORK / "games.json").read_text())
    for i, name in enumerate(games, start=1):
        fetch(name)
        if i % 10 == 0:
            print(f"{i}/{len(games)}", flush=True)


def game_rows(game: dict, raw: pd.DataFrame) -> list[dict]:
    """Part 1's per-shot loop, calling its frozen timeline, release and feature functions."""
    game_id = game["gameid"]
    tl = sv.timeline(game)
    rows = []
    for shot in raw.itertuples():
        rec = {"game_id": game_id, "game_event_id": str(shot.GAME_EVENT_ID), "status": "ok"}
        period = tl.get(int(shot.PERIOD))
        chart_t = shot.MINUTES_REMAINING * 60 + shot.SECONDS_REMAINING
        if period is None or shot.PLAYER_ID not in period["index"]:
            rec["status"] = "no_tracking"
        elif (r := sv.release(period, int(shot.PLAYER_ID), chart_t)) is None:
            rec["status"] = "release_not_found"
        else:
            s = period["xy"][r, period["index"][int(shot.PLAYER_ID)]]
            hoop = np.min(np.hypot(*(sv.HOOPS - s).T))
            rec.update(
                release_clock=float(period["clock"][r]),
                release_minus_chart_s=float(period["clock"][r] - chart_t),
                hoop_dist_ft=float(hoop),
                **sv.features(period, int(shot.PLAYER_ID), r),
            )
        rows.append(rec)
    return rows


def _record(path: Path, name: str, extra: dict) -> None:
    table = json.loads(path.read_text()) if path.exists() else {}
    table[name] = extra
    path.write_text(json.dumps(table, indent=1))


def load_game(archive: Path) -> tuple[dict, float]:
    """Extract one archive; GameFailed if it is empty or corrupt."""
    import py7zr

    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    try:
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(TMP)
        found = list(TMP.glob("*.json"))
        if not found:
            raise GameFailed("empty archive (no tracking JSON)")
        (path,) = found
        json_mb = path.stat().st_size / 1e6
        return json.loads(path.read_text()), json_mb
    except GameFailed:
        raise
    except Exception as err:
        raise GameFailed(f"corrupt archive: {type(err).__name__}: {err}"[:300]) from err
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


def build(limit: int | None = None) -> None:
    """Resumable: skips games already processed or recorded as failed."""
    games = json.loads((WORK / "games.json").read_text())[:limit]
    (WORK / "games").mkdir(parents=True, exist_ok=True)
    skipped = WORK / "skipped_games.json"
    for i, name in enumerate(games, start=1):
        out = WORK / "games" / name.replace(".7z", ".parquet")
        if out.exists() or (skipped.exists() and name in json.loads(skipped.read_text())):
            continue
        t0 = time.time()
        archive = fetch(name)
        size_mb = archive.stat().st_size / 1e6
        t1 = time.time()
        try:
            try:
                game, json_mb = load_game(archive)
            except GameFailed:
                archive.unlink()  # one fresh download before a corrupt archive is recorded
                archive = fetch(name)
                game, json_mb = load_game(archive)
            t2 = time.time()
            game_id = game["gameid"]
            raw, _ = patient(lambda: sv.nba_records(game_id), "NBA API")
            if raw.empty:
                raise GameFailed(f"no shots in the NBA shot chart for {game_id}")
            t3 = time.time()
            rows = game_rows(game, raw)
            del game
        except GameFailed as err:
            _record(skipped, name, {"reason": str(err), "archive_mb": round(size_mb, 3)})
            archive.unlink(missing_ok=True)
            print(f"{i}/{len(games)} {name}: EXCLUDED ({err})", flush=True)
            continue
        pd.DataFrame(rows).to_parquet(out, index=False)
        archive.unlink()
        t4 = time.time()
        _record(
            WORK / "timing.json",
            name,
            {
                "archive_mb": round(size_mb, 2),
                "json_mb": round(json_mb, 1),
                "download_s": round(t1 - t0, 1),
                "extract_load_s": round(t2 - t1, 1),
                "nba_api_s": round(t3 - t2, 1),
                "features_s": round(t4 - t3, 1),
                "total_s": round(t4 - t0, 1),
            },
        )
        stamp = time.strftime("%H:%M:%S")
        print(
            f"{stamp} {i}/{len(games)} {name} {game_id}: {len(rows)} shots, {t4 - t0:.0f}s",
            flush=True,
        )
    print(
        f"build finished: {len(list((WORK / 'games').glob('*.parquet')))} games processed",
        flush=True,
    )


# ---------------------------------------------------------------- cohorts (outcomes read)

PART1_REPORT = Path("reports/sportvu_ceiling")
DEFENDER = [
    "sv_def_ft",
    "sv_def_min_1s_ft",
    "sv_def_mean_1s_ft",
    "sv_second_def_ft",
    "sv_def_closing_fps",
]
MOVEMENT = ["sv_shooter_speed_fps", "sv_shooter_move_1s_ft"]
POSSESSION = ["sv_touch_s3", "sv_dribbles3", "sv_catch_and_shoot3"]
GROUPS = {
    "defender": DEFENDER,
    "shooter movement": MOVEMENT,
    "possession": POSSESSION,
    "release height": ["sv_release_z_ft"],
}
EXTRAS = [f for f in sv.S_ALL if f not in sv.S7]
SIZES = [0.25, 0.5, 0.75, 1.0]
DEF_BINS = [0, 2, 4, 6, 10, 100]


def usable_games(work: Path) -> list[str]:
    """Selected games that were processed, excluding recorded skips.

    Raises RuntimeError if any game was neither processed nor recorded as skipped.
    """
    games = json.loads((work / "games.json").read_text())
    path = work / "skipped_games.json"
    skipped = set(json.loads(path.read_text())) if path.exists() else set()
    missing = [
        g
        for g in games
        if g not in skipped and not (work / "games" / g.replace(".7z", ".parquet")).exists()
    ]
    if missing:
        raise RuntimeError(f"{len(missing)} games neither processed nor recorded: {missing[:3]}")
    return [g for g in games if g not in skipped]


def tracking(work: Path) -> pd.DataFrame:
    """Tracking-feature rows of every usable game, with a ``shot_id`` column."""
    tables = [
        pd.read_parquet(work / "games" / g.replace(".7z", ".parquet")) for g in usable_games(work)
    ]
    track = pd.concat(tables, ignore_index=True)
    track["shot_id"] = "nba:" + track["game_id"] + ":" + track["game_event_id"]
    return track


def cohort(works: list[Path]) -> pd.DataFrame:
    """Part 1's cohort() over one or more processed game sets (same steps, same order)."""
    from nba_api.stats.static import teams

    from nba_shots import basketevent as be
    from nba_shots.data import add_player_history
    from nba_shots.vision import normalize_recent

    track = pd.concat([tracking(w) for w in works], ignore_index=True)
    ids = sorted(track["game_id"].unique())
    raw = pd.concat(
        [pd.read_csv(sv.NBA / f"{g}_shots.csv", dtype={"GAME_ID": str}) for g in ids],
        ignore_index=True,
    )
    abbreviations = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
    shots = normalize_recent(raw, sv.SEASON, abbreviations).merge(
        be._chart_columns(raw), on="shot_id", how="left", validate="one_to_one"
    )
    blocked = set()
    for g in ids:
        plays = pd.read_csv(sv.NBA / f"{g}_plays.csv", dtype={"clock": str})
        blocked |= {f"nba:{g}:{a}" for a in be.blocked_events(plays)}
    shots["blocked"] = shots["shot_id"].isin(blocked)
    shots = add_player_history(shots)
    return shots.merge(
        track.drop(columns=["game_id", "game_event_id"]),
        on="shot_id",
        how="left",
        validate="one_to_one",
    )


def jump_pool(shots: pd.DataFrame) -> pd.DataFrame:
    """Unblocked jump shots as one ``cv`` pool with date-blocked folds."""
    from scripts import h1_round4 as r4

    pool = shots.loc[shots["shot_family"].eq("jump") & ~shots["blocked"]].copy()
    pool = pool.assign(split="cv").reset_index(drop=True)
    pool["fold"] = r4.models.date_folds(pool, r4.FOLDS)
    return pool


# ---------------------------------------------------------------- shared helpers


def game_bootstrap(delta: np.ndarray, games: np.ndarray, reps: int = 1000, seed: int = 42):
    """paired_comparison's whole-game bootstrap for any per-shot difference."""
    g = pd.DataFrame({"game": games, "delta": delta}).groupby("game")["delta"]
    sums, sizes = g.sum().to_numpy(), g.size().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(reps, len(sums)))
    lo, hi = np.quantile(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1), [0.025, 0.975])
    return float(np.mean(delta)), float(lo), float(hi)


def pooled(estimates: list[tuple[float, float]]) -> dict:
    """Fixed-effect inverse-variance pooling of (delta, se) pairs."""
    w = np.array([1 / se**2 for _, se in estimates])
    d = np.array([x for x, _ in estimates])
    est, se = float((w * d).sum() / w.sum()), float(np.sqrt(1 / w.sum()))
    return {"delta": est, "lo": est - 1.96 * se, "hi": est + 1.96 * se, "se": se}


def setup(sub: str):
    """Return ``h1_round4`` configured for this study, caching CV runs in ``WORK/<sub>``."""
    from scripts import h1_round4 as r4

    r4.allow(sv.S_ALL)
    r4.WORK = WORK / sub  # never part 1's artifacts/sportvu/cv cache
    return r4


def update_summary(key: str, value) -> None:
    """Set ``key`` in ``REPORT/summary.json``, keeping the other entries."""
    from nba_shots.common import write_json
    from scripts import h1_round4 as r4

    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary.setdefault("protocol", "docs/sportvu_ceiling_2.md")
    summary.setdefault("data_commit", sv.COMMIT)
    summary[key] = value
    write_json(path, r4.clean(summary))


def comparison_row(r4, label: str, cand: pd.DataFrame, base: pd.DataFrame) -> dict:
    """One results row: seed-averaged paired comparison of ``cand`` against ``base``, the gain
    relative
    to the baseline Brier score and the number of seeds where ``cand`` is better.
    """
    c = r4.compare(r4.seed_mean(cand), r4.seed_mean(base))
    seeds = r4.per_seed_gains(cand, base)
    b = r4._brier(base)
    return {
        "comparison": label,
        **c,
        "relative_pct": 100 * -c["delta"] / b,
        "seeds_better": sum(g > 0 for g in seeds),
        "gain_per_seed": seeds,
        "brier_candidate": r4._brier(cand),
        "brier_baseline": b,
    }


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def interval_figure(rows: list[dict], path: Path, title: str, xlabel: str) -> None:
    """Plot each row's delta and 95% interval as a horizontal interval chart."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.3), dpi=200)
    for i, row in enumerate(rows[::-1]):
        c = row.get("colour", "#2a78d6")
        ax.plot([row["lo"], row["hi"]], [i, i], color=c, linewidth=2)
        ax.plot(row["delta"], i, "o", color=c, markersize=5)
    ax.axvline(0, color="#0b0b0b", linewidth=0.8)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows[::-1]], fontsize=7.5)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- leak checks and gradient


def diff_interval(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    """Difference of two proportions (a - b) with a normal-approximation 95% interval."""
    pa, pb = a.mean(), b.mean()
    se = np.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
    return float(pa - pb), float(pa - pb - 1.96 * se), float(pa - pb + 1.96 * se)


def leak_checks(pool: pd.DataFrame, excluded: dict) -> dict:
    """Checks that release detection does not leak the outcome: detection rate and release timing
    for
    makes versus misses, plus the excluded games.
    """
    from scipy.stats import spearmanr

    found = pool["status"].eq("ok")
    make, miss = found[pool["y_true"].eq(1)], found[pool["y_true"].eq(0)]
    d, lo, hi = diff_interval(make, miss)
    timing = pool.loc[found].groupby("y_true")["release_minus_chart_s"]
    medians = timing.median()
    return {
        "games": int(pool["game_id"].nunique()),
        "jump_shots": len(pool),
        "date_min": pool["game_date"].min(),
        "date_max": pool["game_date"].max(),
        "make_rate": float(pool["y_true"].mean()),
        "excluded_games": excluded,
        "status_counts": pool["status"].value_counts().to_dict(),
        "found_rate_miss": float(miss.mean()),
        "found_rate_make": float(make.mean()),
        "found_rate_make_minus_miss": {"delta": d, "lo": lo, "hi": hi},
        "flag_detection": bool(lo > 0 or hi < 0),
        "make_rate_found": float(pool.loc[found, "y_true"].mean()),
        "make_rate_not_found": float(pool.loc[~found, "y_true"].mean()),
        "release_minus_chart_s_by_outcome": timing.describe().to_dict(orient="index"),
        "flag_timing": bool(abs(medians.get(1, np.nan) - medians.get(0, np.nan)) > 0.2),
        # A few chart rows have a blank shot distance (none in part 1): those pairs are left out
        # of the correlation and counted.
        "hoop_dist_vs_shot_distance_spearman": float(
            spearmanr(
                pool.loc[found, "hoop_dist_ft"],
                pool.loc[found, "shot_distance"],
                nan_policy="omit",
            ).statistic
        ),
        "shot_distance_blank_with_release": int(pool.loc[found, "shot_distance"].isna().sum()),
        "shot_distance_blank_all": int(pool["shot_distance"].isna().sum()),
        "hoop_dist_minus_shot_distance_median_ft": float(
            (pool.loc[found, "hoop_dist_ft"] - pool.loc[found, "shot_distance"]).median()
        ),
        "release_more_than_6_5s_before_chart": int(
            (pool.loc[found, "release_minus_chart_s"] > 6.5).sum()
        ),
        "feature_summary": pool[sv.S_ALL].describe().to_dict(),
    }


def gradient(full: pd.DataFrame, fresh_ids: set[str]) -> pd.DataFrame:
    """E: make rate by nearest-defender distance; all games, then fresh and part-1 games."""
    have = full.loc[full["status"].eq("ok")]
    bins = pd.cut(have["sv_def_ft"], DEF_BINS)
    labels = {"(0, 2]": "0-2", "(2, 4]": "2-4", "(4, 6]": "4-6", "(6, 10]": "6-10"}
    is_fresh = have["game_id"].isin(fresh_ids).to_numpy()
    rows = []
    for part, mask in [
        ("all", np.ones(len(have), bool)),
        ("fresh", is_fresh),
        ("part 1", ~is_fresh),
    ]:
        g = have.loc[mask].groupby(bins[mask], observed=True)["y_true"].agg(["size", "mean"])
        for b, r in g.iterrows():
            rows.append(
                {
                    "games": part,
                    "def_ft": labels.get(str(b), "10+"),
                    "shots": int(r["size"]),
                    "make_rate": float(r["mean"]),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A, B, E: confirm


def excluded_games() -> dict:
    """Games recorded as skipped, with the reason for each."""
    path = WORK / "skipped_games.json"
    return json.loads(path.read_text()) if path.exists() else {}


def confirm() -> None:
    """Confirmation stage: check that part 1's cohort reproduces, then compare models with and
    without
    the SportVU features on the combined games and write the tables to ``REPORT``.
    """
    r4 = setup("cv")
    REPORT.mkdir(parents=True, exist_ok=True)
    # This module's cohort() reproduces part 1's cohort exactly on part 1's games.
    ref = sv.cohort()
    p1 = cohort([sv.WORK])
    pd.testing.assert_frame_equal(
        p1[ref.columns].sort_values("shot_id").reset_index(drop=True),
        ref.sort_values("shot_id").reset_index(drop=True),
    )
    pool = jump_pool(cohort([WORK]))
    checks = leak_checks(pool, excluded_games())
    print(json.dumps(r4.clean(checks), indent=1, default=str)[:3000], flush=True)
    update_summary("leak_checks", checks)

    runs = {
        "B": r4.cv_predictions(pool, "B", None, True),
        "BS": r4.cv_predictions(pool, "BS", sv.S_ALL, True),
        "BS7": r4.cv_predictions(pool, "BS7", sv.S7, True),
        "BS10": r4.cv_predictions(
            pool, "BS10", [f for f in sv.S_ALL if f != "sv_release_z_ft"], True
        ),
    }
    part1 = {
        r["comparison"].split(" ")[0]: r
        for r in json.loads((PART1_REPORT / "summary.json").read_text())["comparisons"]
    }
    rows = []
    for label, cand in [("BS - B (primary)", "BS"), ("BS7 - B", "BS7"), ("BS10 - B", "BS10")]:
        row = comparison_row(r4, label, runs[cand], runs["B"])
        p1row = part1[cand]
        both = pooled([(p1row["delta"], p1row["se"]), (row["delta"], row["se"])])
        row.update(
            part1_delta=p1row["delta"],
            part1_lo=p1row["lo"],
            part1_hi=p1row["hi"],
            pooled_delta=both["delta"],
            pooled_lo=both["lo"],
            pooled_hi=both["hi"],
        )
        rows.append(row)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
    verdict = "confirmed" if rows[0]["hi"] < 0 else "not confirmed"
    pd.DataFrame(rows).to_csv(REPORT / "confirmation.csv", index=False)
    update_summary("A_confirmation", {"verdict": verdict, "comparisons": rows})

    extras = {"features": EXTRAS}
    extras["fresh"] = comparison_row(r4, "BS - BS7 (fresh)", runs["BS"], runs["BS7"])
    cached = [sv.WORK / "cv" / f"{m}.csv" for m in ("BS", "BS7")]
    if all(p.exists() for p in cached):
        bs, bs7 = (pd.read_csv(p, dtype={"game_id": str}) for p in cached)
        extras["part1"] = comparison_row(r4, "BS - BS7 (part 1, cached)", bs, bs7)
    else:
        extras["part1"] = "part 1 predictions not cached locally"
    table = [v for v in extras.values() if isinstance(v, dict)]
    pd.DataFrame(table).to_csv(REPORT / "extras.csv", index=False)
    update_summary("B_extras", extras)
    for v in table:
        print("B:", v["comparison"], round(v["delta"], 5), round(v["lo"], 5), round(v["hi"], 5))

    figure_rows = []
    for row in rows:
        name = row["comparison"].split(" ")[0]
        for who, prefix, c in [
            ("part 1 (79 games)", "part1_", "#7d7c78"),
            ("part 2 (fresh)", "", "#2a78d6"),
            ("pooled", "pooled_", "#0b0b0b"),
        ]:
            figure_rows.append(
                {
                    "label": f"{name} - B, {who}",
                    "delta": row[f"{prefix}delta"],
                    "lo": row[f"{prefix}lo"],
                    "hi": row[f"{prefix}hi"],
                    "colour": c,
                }
            )
    interval_figure(
        figure_rows,
        REPORT / "effect_intervals.png",
        "SportVU tracking vs plain XGBoost: part 1, part 2 and pooled (95% intervals)",
        "Brier difference, tracking model - B (negative = tracking better)",
    )

    full = jump_pool(cohort([sv.WORK, WORK]))
    grad = gradient(full, set(pool["game_id"]))
    grad.to_csv(REPORT / "defender_gradient.csv", index=False)
    update_summary("E_gradient", grad.to_dict(orient="records"))
    print(grad.to_string(index=False))


# ---------------------------------------------------------------- C: ablation


def ablation_variants() -> dict[str, list[str]]:
    """Feature lists for every ablation run: drop-one for each S feature, then the groups."""
    out = {f"drop {f}": [g for g in sv.S_ALL if g != f] for f in sv.S_ALL}
    for group, drop in GROUPS.items():
        if len(drop) > 1:
            out[f"drop {group} group"] = [g for g in sv.S_ALL if g not in drop]
    return out


def run_name(label: str) -> str:
    """Cache name for an ablation run (for example ``drop x`` -> ``BS_minus_x``)."""
    return "BS_" + label.replace("drop ", "minus_").replace(" ", "_")


def ablate() -> None:
    """Drop each SportVU feature (or group) in turn and record the change against the full set."""
    r4 = setup("cv")
    pool = jump_pool(cohort([WORK]))
    bs = r4.cv_predictions(pool, "BS", sv.S_ALL, True)
    rows = []
    for label, feats in ablation_variants().items():
        run = r4.cv_predictions(pool, run_name(label), feats, True)
        kind = "group" if label.endswith("group") else "single"
        rows.append({**comparison_row(r4, label, run, bs), "kind": kind})
        print(label, round(rows[-1]["delta"], 5), flush=True)
        if label == "drop sv_release_z_ft":  # the release-height group is this same model
            rows.append({**rows[-1], "comparison": "drop release height group", "kind": "group"})
    table = pd.DataFrame(rows).sort_values(["kind", "delta"], ascending=[False, False])
    table.to_csv(REPORT / "ablation.csv", index=False)
    update_summary("C_ablation", table.to_dict(orient="records"))
    colour = {"single": "#2a78d6", "group": "#d9822b"}
    interval_figure(
        [
            {**r, "label": r["comparison"], "colour": colour[r["kind"]]}
            for r in table.to_dict(orient="records")
        ],
        REPORT / "ablation.png",
        "Fresh games: Brier change when features are removed from BS (exploratory)",
        "Brier difference, BS without the features - BS (positive = the features helped)",
    )


# ---------------------------------------------------------------- D: learning curve


def curve_splits(pool: pd.DataFrame) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Scored block = the latest date block; train on the most recent p of the earlier games."""
    held = (pool["fold"] == pool["fold"].max()).to_numpy()
    earlier = (
        pool.loc[~held, ["game_id", "game_date"]]
        .drop_duplicates()
        .sort_values(["game_date", "game_id"])["game_id"]
        .tolist()
    )
    out = {}
    for p in SIZES:
        keep = set(earlier[len(earlier) - int(np.ceil(p * len(earlier))) :])
        out[p] = (pool["game_id"].isin(keep).to_numpy() & ~held, held)
    return out


def curve_predictions(r4, pool, name, feats, p, fit, held) -> pd.DataFrame:
    """Predictions of one design at training share ``p`` for every seed (cached per share)."""
    path = r4.WORK / f"{name}_{int(p * 100)}.csv"
    if not path.exists():
        frames = []
        for seed in r4.SEEDS:
            prob = r4.fit_predict(pool[fit], pool[held], feats, seed)
            frames.append(
                pool.loc[held, r4.ID].assign(model=name, seed=seed, p_make=prob, status="ok")
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return pd.read_csv(path, dtype={"game_id": str})


def curve() -> None:
    """Learning curve: compare the SportVU features with the base model at growing chronological
    training shares; writes ``learning_curve.csv`` and a figure to ``REPORT``.
    """
    r4 = setup("curve")
    pool = jump_pool(cohort([sv.WORK, WORK]))
    runs, rows = {}, []
    for p, (fit, held) in curve_splits(pool).items():
        assert pool.loc[fit, "game_date"].max() < pool.loc[held, "game_date"].min()
        for name, feats in [("B", None), ("BS", sv.S_ALL)]:
            runs[(name, p)] = curve_predictions(r4, pool, name, feats, p, fit, held)
        row = comparison_row(r4, f"BS - B, {int(p * 100)}%", runs[("BS", p)], runs[("B", p)])
        rows.append(
            {
                "size": p,
                "train_games": int(pool.loc[fit, "game_id"].nunique()),
                "train_shots": int(fit.sum()),
                "train_first_date": pool.loc[fit, "game_date"].min(),
                "train_last_date": pool.loc[fit, "game_date"].max(),
                "scored_first_date": pool.loc[held, "game_date"].min(),
                "scored_last_date": pool.loc[held, "game_date"].max(),
                **row,
            }
        )
        print({k: v for k, v in rows[-1].items() if k != "gain_per_seed"}, flush=True)
    order = pool.loc[pool["fold"] == pool["fold"].max(), "shot_id"]
    sq, games = {}, None
    for k, frame in runs.items():
        m = r4.seed_mean(frame).set_index("shot_id").loc[order]
        sq[k] = (m["p_make"].to_numpy() - m["y_true"].to_numpy()) ** 2
        games = m["game_id"].to_numpy()
    gain = {p: sq[("BS", p)] - sq[("B", p)] for p in SIZES}
    d, lo, hi = game_bootstrap(gain[1.0] - gain[0.25], games)
    reading = (
        "about 1.5% may be a small-data limit, not a ceiling"
        if hi < 0
        else "a stable ceiling for this feature set"
    )
    diff = {"delta_100_minus_25": d, "lo": lo, "hi": hi, "reading": reading}
    assert abs(d - (rows[-1]["delta"] - rows[0]["delta"])) < 1e-9
    pd.DataFrame(rows).to_csv(REPORT / "learning_curve.csv", index=False)
    update_summary("D_learning_curve", {"sizes": rows, "difference": diff})
    print(diff, flush=True)

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=200)
    x = [r["train_games"] for r in rows]
    ax.plot(x, [r["delta"] for r in rows], "o-", color="#2a78d6")
    ax.fill_between(
        x, [r["lo"] for r in rows], [r["hi"] for r in rows], color="#2a78d6", alpha=0.15
    )
    ax.axhline(0, color="#0b0b0b", linewidth=0.8)
    for r in rows:
        ax.annotate(
            f"{int(r['size'] * 100)}%",
            (r["train_games"], r["delta"]),
            fontsize=7,
            textcoords="offset points",
            xytext=(4, 6),
        )
    ax.set_xlabel("Training games (most recent before the scored block)", fontsize=8)
    ax.set_ylabel("Brier, BS - B (negative = tracking better)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        "Learning curve: tracking gain by training size, 95% intervals", loc="left", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(REPORT / "learning_curve.png")
    plt.close(fig)


if __name__ == "__main__":
    command, args = sys.argv[1], [int(a) for a in sys.argv[2:]]
    {
        "select": select,
        "download": download,
        "build": build,
        "confirm": confirm,
        "ablate": ablate,
        "curve": curve,
    }[command](*args)
