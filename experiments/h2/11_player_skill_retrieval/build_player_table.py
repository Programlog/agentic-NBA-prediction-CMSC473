"""Experiment 11, step 1: the prior-season player table, k, and data_audit.json.

    PYTHONPATH=src uv run --frozen --all-extras python \
        experiments/h2/11_player_skill_retrieval/build_player_table.py

Downloads one nba_api response (cached under data/, never committed; a cached response is reused)
and writes, next to this file:
  player_prior_season.csv  one row per H1-cohort player: name, 2024-25 FGM/FGA by zone and overall
                           (zeros for players with no 2024-25 regular-season shots)
  data_audit.json          endpoint and parameters, pull date, league rates, k and how it was
                           chosen (training-split shots only), and coverage per split
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import player_skill as ps  # noqa: E402

COHORT = Path("data/processed/basketevent_cohort_rebuild/shots.parquet")
ENDPOINT = (
    "stats.nba.com/stats/leaguedashplayershotlocations (nba_api LeagueDashPlayerShotLocations)"
)
REQUEST = {
    "season": ps.SEASON,
    "season_type_all_star": ps.SEASON_TYPE,
    "distance_range": "By Zone",
    "per_mode_detailed": "Totals",
}


def fetch() -> dict:
    if ps.RAW.exists():
        return json.loads(ps.RAW.read_text())
    from nba_api.stats.endpoints import leaguedashplayershotlocations

    time.sleep(1.0)  # one request; rate-limited anyway
    raw = leaguedashplayershotlocations.LeagueDashPlayerShotLocations(
        **REQUEST, timeout=60
    ).get_dict()
    ps.RAW.parent.mkdir(parents=True, exist_ok=True)
    ps.RAW.write_text(json.dumps(raw))
    return raw


def main() -> None:
    from nba_api.stats.static import players

    raw = fetch()
    league_table = ps.parse(raw)
    league = ps.league_rates(league_table)

    shots = pd.read_parquet(COHORT)
    population = shots.loc[shots.shot_family.eq("jump") & ~shots.blocked.astype(bool)].copy()
    population["player_id"] = population.player_id.astype(str)
    zones = sorted(set(population.shot_zone))
    if not set(zones) <= ps.COHORT_ZONES:
        raise ValueError(f"Cohort zones {zones} do not match the response's zones")

    cohort_players = pd.DataFrame({"player_id": sorted(set(population.player_id))})
    table = cohort_players.merge(league_table, on="player_id", how="left")
    table["has_prior_season"] = table["overall|FGA"].fillna(0).gt(0)
    counts = [c for c in table if c.endswith("|FGM") or c.endswith("|FGA")]
    table[counts] = table[counts].fillna(0).astype(int)
    names = {str(p["id"]): p["full_name"] for p in players.get_players()}
    table.insert(1, "player_name", table.player_id.map(names))
    unresolved = table.loc[table.player_name.isna(), "player_id"].tolist()
    table.to_csv(ps.TABLE, index=False)

    choice = ps.choose_k(population.loc[population.split.eq("train")], table, league)
    coverage = {}
    for split, part in population.groupby("split"):
        f = ps.shot_features(part, table, league, choice["k"])
        missing_players = set(part.player_id) - set(table.player_id[table.has_prior_season])
        coverage[split] = {
            "shots": len(part),
            "players": int(part.player_id.nunique()),
            "shots_without_prior_season": int((~f.ps_has_prior_season).sum()),
            "players_without_prior_season": len(missing_players),
            "shots_with_zero_zone_attempts": int(f.ps_zone_attempts.eq(0).sum()),
        }
    audit = {
        "endpoint": ENDPOINT,
        "request": REQUEST,
        "response_parameters": raw["parameters"],
        "raw_cache": str(ps.RAW).replace("\\", "/"),
        "pulled_at": datetime.fromtimestamp(ps.RAW.stat().st_mtime, timezone.utc).isoformat(),
        "player_names": "nba_api.stats.static.players (bundled list), by player_id",
        "unresolved_names": unresolved,
        "season_last_day": ps.SEASON_LAST_DAY.isoformat(),
        "cohort_first_day": ps.COHORT_FIRST_DAY.isoformat(),
        "zone_definition": "SHOT_ZONE_BASIC (cohort shot_zone); 'Corner 3' (both corners) unused",
        "players_in_response": len(league_table),
        "league_rates_2024_25": league,
        "league_attempts_2024_25": {
            z: int(league_table[f"{z}|FGA"].sum()) for z in [*ps.ZONES, "overall"]
        },
        "k": choice["k"],
        "k_method": (
            "Grid " + str(ps.K_GRID) + "; for each rate separately, the k whose shrunk rate has "
            "the lowest Brier score as a prediction of the training-split H1 shots' outcomes "
            "(6,442 shots); ties go to the smaller k. No validation or test shot is read."
        ),
        "k_recalibrated_log_loss_by_grid": choice["recalibrated_log_loss_by_k"],
        "k_raw_brier_by_grid": choice["raw_brier_by_k"],
        "coverage_by_split": coverage,
    }
    ps.AUDIT.write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: audit[k]
                for k in ["k", "league_rates_2024_25", "coverage_by_split", "unresolved_names"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
