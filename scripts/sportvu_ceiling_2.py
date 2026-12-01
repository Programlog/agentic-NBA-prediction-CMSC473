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


if __name__ == "__main__":
    command, args = sys.argv[1], [int(a) for a in sys.argv[2:]]
    {"select": select, "download": download, "build": build}[command](*args)
