"""Experiment 11: prior-season (2024-25 regular season) shooting by zone, as per-shot features.

The raw source is one ``LeagueDashPlayerShotLocations`` response (distance range "By Zone"),
whose zones are the NBA shot chart's ``SHOT_ZONE_BASIC``, the cohort's ``shot_zone`` field.
Nothing here reads 2025-26 statistics: ``check_source`` refuses any response that is not the
2024-25 regular season with no date filter, and that season ended before the cohort's first game.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path("data/h2_11_prior_season/leaguedashplayershotlocations_2024-25_by_zone.json")
TABLE = HERE / "player_prior_season.csv"
AUDIT = HERE / "data_audit.json"

SEASON, SEASON_TYPE = "2024-25", "Regular Season"
SEASON_LAST_DAY = date(2025, 4, 13)  # last day of the 2024-25 regular season
COHORT_FIRST_DAY = date(2025, 10, 22)  # first game in the BasketEvent 2025-26 cohort
# The response's zones; "Corner 3" repeats the two corners and is not used.
ZONES = [
    "Restricted Area",
    "In The Paint (Non-RA)",
    "Mid-Range",
    "Left Corner 3",
    "Right Corner 3",
    "Above the Break 3",
    "Backcourt",
]
COHORT_ZONES = set(ZONES) - {"Backcourt"}  # zones that occur among the cohort's jump shots
PS_FEATURES = [
    "ps_zone_attempts",
    "ps_zone_make_rate",
    "ps_overall_attempts",
    "ps_overall_make_rate",
]
K_GRID = [0, 5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]

if SEASON_LAST_DAY >= COHORT_FIRST_DAY:
    raise ValueError("Prior-season data must end before the cohort's first game")


def check_source(raw: dict) -> None:
    """Refuse anything but the 2024-25 regular season, totals, by zone, with no date filter."""
    p = raw["parameters"]
    expected = {
        "Season": SEASON,
        "SeasonType": SEASON_TYPE,
        "DistanceRange": "By Zone",
        "PerMode": "Totals",
        "DateFrom": "",
        "DateTo": "",
        "Month": 0,
        "LastNGames": 0,
    }
    wrong = {k: p.get(k) for k, v in expected.items() if p.get(k) != v}
    if wrong:
        raise ValueError(f"Prior-season source has unexpected parameters: {wrong}")
    if int(SEASON[:4]) + 1 > COHORT_FIRST_DAY.year or SEASON == "2025-26":
        raise ValueError("Prior-season features must come from 2024-25 or earlier")


def parse(raw: dict) -> pd.DataFrame:
    """One row per player: name and FGM/FGA in each zone."""
    check_source(raw)
    rs = raw["resultSets"]
    zones = rs["headers"][0]["columnNames"]
    columns = rs["headers"][1]["columnNames"]
    skip = rs["headers"][0]["columnsToSkip"]
    if zones[: len(ZONES)] != ZONES or columns[:skip] != [
        "PLAYER_ID",
        "PLAYER_NAME",
        "TEAM_ID",
        "TEAM_ABBREVIATION",
        "AGE",
        "NICKNAME",
    ]:
        raise ValueError("Unexpected response layout")
    rows = []
    for values in rs["rowSet"]:
        row = {"player_id": str(values[0]), "name_in_response": values[1]}
        for i, zone in enumerate(ZONES):
            fgm, fga = values[skip + 3 * i], values[skip + 3 * i + 1]
            row[f"{zone}|FGM"], row[f"{zone}|FGA"] = int(fgm or 0), int(fga or 0)
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.player_id.duplicated().any():
        raise ValueError("A player appears twice in the response")
    table["overall|FGM"] = table[[f"{z}|FGM" for z in ZONES]].sum(axis=1)
    table["overall|FGA"] = table[[f"{z}|FGA" for z in ZONES]].sum(axis=1)
    return table


def league_rates(table: pd.DataFrame) -> dict:
    """2024-25 league make rate per zone and overall (all players in the response)."""
    return {
        z: float(table[f"{z}|FGM"].sum() / table[f"{z}|FGA"].sum()) for z in [*ZONES, "overall"]
    }


def shrink(makes, attempts, prior: float, k: float):
    """(makes + k * prior) / (attempts + k); with no attempts, the prior (league) rate."""
    makes, attempts = np.asarray(makes, float), np.asarray(attempts, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = (makes + k * prior) / (attempts + k)
    return np.where(attempts > 0, rate, prior)


def shot_features(shots: pd.DataFrame, table: pd.DataFrame, league: dict, k: dict) -> pd.DataFrame:
    """The four ps features for each shot (shot_id, player_id, shot_zone); missing players get
    zero attempts and the league rates. Adds ``ps_has_prior_season`` for reporting only."""
    if set(shots.shot_zone) - COHORT_ZONES:
        raise ValueError(f"Unknown shot zones: {set(shots.shot_zone) - COHORT_ZONES}")
    merged = shots[["shot_id", "player_id", "shot_zone"]].merge(
        table, on="player_id", how="left", validate="many_to_one"
    )
    out = pd.DataFrame({"shot_id": merged.shot_id})
    out["ps_has_prior_season"] = merged["overall|FGA"].fillna(0).gt(0).to_numpy()
    zone_fgm = np.array([merged.at[i, f"{z}|FGM"] for i, z in enumerate(merged.shot_zone)], float)
    zone_fga = np.array([merged.at[i, f"{z}|FGA"] for i, z in enumerate(merged.shot_zone)], float)
    zone_fgm, zone_fga = np.nan_to_num(zone_fgm), np.nan_to_num(zone_fga)
    prior = merged.shot_zone.map(league).to_numpy(float)
    out["ps_zone_attempts"] = zone_fga.astype(int)
    out["ps_zone_make_rate"] = [
        float(shrink(m, a, p, k["zone"])) for m, a, p in zip(zone_fgm, zone_fga, prior)
    ]
    o_fgm = merged["overall|FGM"].fillna(0).to_numpy(float)
    o_fga = merged["overall|FGA"].fillna(0).to_numpy(float)
    out["ps_overall_attempts"] = o_fga.astype(int)
    out["ps_overall_make_rate"] = shrink(o_fgm, o_fga, league["overall"], k["overall"])
    # Rounded once here, so the supervised models and the prompts see the same values.
    out[["ps_zone_make_rate", "ps_overall_make_rate"]] = out[
        ["ps_zone_make_rate", "ps_overall_make_rate"]
    ].round(4)
    return out


def recalibrated_log_loss(rate, y) -> float:
    """In-sample log loss of y ~ a + b * logit(rate): how informative the rate is, whatever its
    level (2024-25 rates cover every shot type; the cohort is jump shots only)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    r = np.clip(np.asarray(rate, float), 1e-4, 1 - 1e-4)
    x = np.log(r / (1 - r)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
    return float(log_loss(y, model.predict_proba(x)[:, 1]))


def choose_k(train: pd.DataFrame, table: pd.DataFrame, league: dict) -> dict:
    """k for each rate: the grid value whose shrunk rate gives the lowest recalibrated log loss
    on training-split outcomes (ties: the smaller k). Training shots only. The raw Brier score
    of each rate is also reported."""
    if not train.split.eq("train").all():
        raise ValueError("k is chosen on training-split shots only")
    scores = {"zone": {}, "overall": {}}
    raw_brier = {"zone": {}, "overall": {}}
    y = train.y_true.to_numpy()
    for k in K_GRID:
        f = shot_features(train, table, league, {"zone": k, "overall": k})
        for name in ("zone", "overall"):
            rate = f[f"ps_{name}_make_rate"].to_numpy()
            scores[name][k] = recalibrated_log_loss(rate, y)
            raw_brier[name][k] = float(np.mean((rate - y) ** 2))
    chosen = {name: min(K_GRID, key=lambda k: (s[k], k)) for name, s in scores.items()}
    return {"k": chosen, "recalibrated_log_loss_by_k": scores, "raw_brier_by_k": raw_brier}


def load() -> tuple[pd.DataFrame, dict, dict]:
    """The committed player table, league rates and k (from data_audit.json)."""
    table = pd.read_csv(TABLE, dtype={"player_id": str})
    audit = json.loads(AUDIT.read_text())
    return table, audit["league_rates_2024_25"], audit["k"]
