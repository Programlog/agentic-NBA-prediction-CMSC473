"""Experiment 12: exclusion list, fresh pool and the fixed shot ordering (no outcomes read).

    PYTHONPATH=src uv run --frozen python experiments/h2/12_replication_of_02/selection.py
    PYTHONPATH=src uv run --frozen python experiments/h2/12_replication_of_02/selection.py --n N

Without ``--n``: writes ``exclusions.csv`` (every Kaggle test shot ID in any committed file) and
``pool.json`` (fresh-pool counts and the full ordering's checksum). With ``--n N``: also writes
``selection.csv``, the first N rows of the fixed ordering.

The ordering never reads ``y_true``: games are ranked by a seeded hash of the game ID, shots within
a game by a seeded hash of the shot ID (the same hashes as 02's ``balanced_games_v1``), and the
ordering takes one shot from every game in game order, then a second from every game, and so on,
up to ``MAX_PER_GAME``. Every N is therefore a prefix of the same ordering, spread over as many
games as possible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SHOTS = Path("artifacts/day1/prepared/shots.parquet")
SHOTS_SHA256 = "4528a5be2a3bfca9349043a9e2c5331bb2096fdf568bcdd297e2e4f9efce69f1"  # 02's data
SEED, MAX_PER_GAME = 42, 4
GIT_PATTERN = "kaggle:00214[0-9]{5}:[0-9]+:[0-9]+"  # POSIX ERE for git grep
# This experiment's own files are not "earlier" selections.
OWN = "experiments/h2/12_replication_of_02/"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank(kind: str, value: str, seed: int = SEED) -> str:
    """02's balanced_games_v1 hash (agents.select_evaluation_rows)."""
    return hashlib.sha256(f"{seed}:{kind}:{value}".encode()).hexdigest()


def committed_kaggle_ids() -> dict[str, set[str]]:
    """Every Kaggle shot ID in any file tracked by git, by file (this experiment's excluded)."""
    out = subprocess.run(
        ["git", "grep", "-o", "-E", GIT_PATTERN, "--", "."],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found: dict[str, set[str]] = {}
    for line in out.splitlines():
        path, _, shot = line.partition(":")
        if not path.startswith(OWN):
            found.setdefault(path, set()).add(shot)
    return found


def load_shots(path: Path = SHOTS) -> pd.DataFrame:
    if sha256(path) != SHOTS_SHA256:
        raise ValueError(f"{path} is not 02's prepared data")
    return pd.read_parquet(path, columns=["shot_id", "game_id", "split"])


def fresh_pool(shots: pd.DataFrame, excluded: set[str]) -> pd.DataFrame:
    test = shots.loc[shots.split.eq("test"), ["shot_id", "game_id"]]
    return test.loc[~test.shot_id.isin(excluded)].reset_index(drop=True)


def ordering(
    pool: pd.DataFrame, seed: int = SEED, max_per_game: int = MAX_PER_GAME
) -> pd.DataFrame:
    """The fixed ordering: round r takes each game's r-th ranked shot, games in hash order."""
    if "y_true" in pool:
        raise ValueError("The ordering must not see outcomes")
    if pool.shot_id.duplicated().any():
        raise ValueError("Shot IDs must be unique")
    games = sorted(pool.game_id.astype(str).unique(), key=lambda g: (rank("game", g, seed), g))
    position = {g: i for i, g in enumerate(games)}
    ranked = pool.assign(
        _game=pool.game_id.astype(str).map(position),
        _shot=pool.shot_id.map(lambda s: rank("shot", s, seed)),
    ).sort_values(["_game", "_shot", "shot_id"])
    ranked["round"] = ranked.groupby("_game").cumcount()
    ranked = ranked.loc[ranked["round"].lt(max_per_game)]
    ranked = ranked.sort_values(["round", "_game"]).reset_index(drop=True)
    ranked["order"] = range(1, len(ranked) + 1)
    return ranked[["order", "shot_id", "game_id", "round"]]


def select(order: pd.DataFrame, n: int) -> pd.DataFrame:
    if not 1 <= n <= len(order):
        raise ValueError(f"N must be between 1 and {len(order)} (at most {MAX_PER_GAME} per game)")
    return order.head(n)[["order", "shot_id", "game_id"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int)
    args = parser.parse_args()
    shots = load_shots()
    by_file = committed_kaggle_ids()
    test_ids = set(shots.shot_id[shots.split.eq("test")])
    excluded = set().union(*by_file.values()) & test_ids
    pd.DataFrame({"shot_id": sorted(excluded)}).to_csv(HERE / "exclusions.csv", index=False)
    pool = fresh_pool(shots, excluded)
    order = ordering(pool)
    summary = {
        "prepared_shots_sha256": SHOTS_SHA256,
        "test_split": {
            "shots": len(test_ids),
            "games": int(shots.game_id[shots.split.eq("test")].nunique()),
        },
        "excluded_test_shots": len(excluded),
        "excluded_by_file": {
            f: len(ids & test_ids) for f, ids in sorted(by_file.items()) if ids & test_ids
        },
        "fresh_pool": {"shots": len(pool), "games": int(pool.game_id.nunique())},
        "ordering": {
            "seed": SEED,
            "max_per_game": MAX_PER_GAME,
            "length": len(order),
            "sha256_of_shot_ids": hashlib.sha256("\n".join(order.shot_id).encode()).hexdigest(),
        },
    }
    (HERE / "pool.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if args.n:
        chosen = select(order, args.n)
        chosen.to_csv(HERE / "selection.csv", index=False, lineterminator="\n")
        # The same line-ending-independent digest as run_frozen.selection_digest.
        digest = hashlib.sha256("\n".join(chosen.shot_id).encode()).hexdigest()
        print(f"selection.csv: first {args.n} of the ordering, shot-ID digest {digest}")


if __name__ == "__main__":
    main()
