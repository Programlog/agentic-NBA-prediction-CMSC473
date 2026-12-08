"""Unit and validation tests for the second SportVU ceiling experiment.

Checks disjoint and reproducible game selection, reuse of frozen extraction
functions, retry handling, feature ablation bookkeeping, chronological
learning-curve splits, paired bootstrap estimates, and pooled statistics.

Usage:
    uv run --all-extras python -m pytest tests/test_sportvu_ceiling_2.py -q
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_shots.models import date_folds
from scripts import sportvu_ceiling as sv
from scripts import sportvu_ceiling_2 as sv2
from tests.test_sportvu_ceiling import SHOOTER, SHOT, synthetic_timeline

GAMES = Path("reports/sportvu_ceiling_2/games.json")


# ---------------------------------------------------------------- disjoint games


def test_fresh_order_excludes_part1_and_is_fixed():
    names = [f"g{i:03d}.7z" for i in range(636)]
    part1 = [names[i] for i in np.random.default_rng(42).choice(636, size=80, replace=False)]
    order = sv2.fresh_order(names, part1)
    assert len(order) == 556 and len(set(order)) == 556
    assert not set(order) & set(part1)
    assert set(order) | set(part1) == set(names)
    assert sv2.fresh_order(list(reversed(names)), part1) == order  # depends on names only


def test_recorded_selection_is_disjoint_from_part1():
    record = json.loads(GAMES.read_text())
    fresh, part1 = record["selected_in_order"], record["part1_excluded"]
    assert len(fresh) == record["n"] == 556 and len(part1) == 80
    assert not set(fresh) & set(part1)
    assert "01.14.2016.CLE.at.SAS.7z" in part1  # part 1's empty archive is excluded too
    local = Path("artifacts/sportvu/games.json")
    if local.exists():
        assert json.loads(local.read_text()) == part1
    if (sv2.WORK / "games.json").exists():
        assert json.loads((sv2.WORK / "games.json").read_text()) == fresh


# ---------------------------------------------------------------- frozen functions


def test_part2_uses_part1_functions_and_constants():
    assert sv2.sv is sv
    assert sv2.EXTRAS == [f for f in sv.S_ALL if f not in sv.S7] and len(sv2.EXTRAS) == 4
    assert set(sv2.EXTRAS) == {
        "sv_def_ft",
        "sv_def_closing_fps",
        "sv_shooter_speed_fps",
        "sv_release_z_ft",
    }


def test_game_rows_calls_part1_timeline_release_and_features(monkeypatch):
    tl = synthetic_timeline()
    calls = {"timeline": 0, "release": 0, "features": 0}
    frozen = {name: getattr(sv, name) for name in calls}

    def spy(name):
        def wrapped(*args, **kwargs):
            calls[name] += 1
            return frozen[name](*args, **kwargs) if name != "timeline" else {1: tl}

        return wrapped

    for name in calls:
        monkeypatch.setattr(sv, name, spy(name))
    chart_t = float(tl["clock"][SHOT]) - 2.5
    raw = pd.DataFrame(
        {
            "GAME_EVENT_ID": [7, 8, 9],
            "PERIOD": [1, 1, 2],
            "PLAYER_ID": [SHOOTER, 999, SHOOTER],
            "MINUTES_REMAINING": [int(chart_t // 60)] * 3,
            "SECONDS_REMAINING": [chart_t % 60] * 3,
        }
    )
    rows = sv2.game_rows({"gameid": "g1"}, raw)
    assert calls == {"timeline": 1, "release": 1, "features": 1}
    assert [r["status"] for r in rows] == ["ok", "no_tracking", "no_tracking"]
    r = frozen["release"](tl, SHOOTER, chart_t)
    assert rows[0]["sv_def_ft"] == pytest.approx(frozen["features"](tl, SHOOTER, r)["sv_def_ft"])


# ---------------------------------------------------------------- network vs data failures


def test_lost_connection_retries_forever_and_never_fails_the_game(monkeypatch):
    state = {"calls": 0, "online_checks": iter([False, False, True])}
    monkeypatch.setattr(sv2.time, "sleep", lambda s: None)
    monkeypatch.setattr(sv2, "online", lambda: next(state["online_checks"], True))

    def flaky():
        state["calls"] += 1
        if state["calls"] < 3:
            raise ConnectionError("down")
        return "ok"

    assert sv2.patient(flaky, "x") == "ok"


def test_errors_while_online_are_retried_three_times_then_recorded(monkeypatch):
    calls = []
    monkeypatch.setattr(sv2.time, "sleep", lambda s: None)
    monkeypatch.setattr(sv2, "online", lambda: True)

    def limited():
        calls.append(1)
        raise TimeoutError("rate limited")

    with pytest.raises(sv2.GameFailed):
        sv2.patient(limited, "NBA API")
    assert len(calls) == 4  # the first try plus 3 retries


# ---------------------------------------------------------------- ablation bookkeeping


def test_ablation_variants():
    v = sv2.ablation_variants()
    singles = {k: f for k, f in v.items() if not k.endswith("group")}
    assert len(singles) == 11
    for feature in sv.S_ALL:
        assert set(sv.S_ALL) - set(singles[f"drop {feature}"]) == {feature}
    groups = [g for gs in sv2.GROUPS.values() for g in gs]
    assert sorted(groups) == sorted(sv.S_ALL)  # the four groups partition the 11 features
    assert len(v) == 11 + 3  # release height's group is the drop-one model, not refit
    for name, drop in sv2.GROUPS.items():
        if len(drop) > 1:
            assert set(sv.S_ALL) - set(v[f"drop {name} group"]) == set(drop)
    names = [sv2.run_name(k) for k in v]
    assert len(set(names)) == len(names) and not {"B", "BS", "BS7", "BS10"} & set(names)
    assert v["drop sv_release_z_ft"] == [f for f in sv.S_ALL if f != "sv_release_z_ft"]


# ---------------------------------------------------------------- learning-curve splits


def curve_pool(seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-10-28", periods=40).strftime("%Y-%m-%d")
    rows = []
    for d in dates:
        for g in range(rng.integers(2, 6)):
            for s in range(5):
                rows.append({"game_id": f"{d}-{g}", "game_date": d, "shot_id": f"{d}-{g}-{s}"})
    pool = pd.DataFrame(rows)
    pool["fold"] = date_folds(pool, 5)
    return pool


def test_curve_splits_never_train_on_scored_block_or_later():
    pool = curve_pool()
    splits = sv2.curve_splits(pool)
    assert list(splits) == [0.25, 0.5, 0.75, 1.0]
    first_scored = pool.loc[pool["fold"] == 4, "game_date"].min()
    sizes = []
    for p, (fit, held) in splits.items():
        assert held.tolist() == (pool["fold"] == 4).tolist()  # same scored shots at every size
        assert not (fit & held).any()
        assert pool.loc[fit, "game_date"].max() < first_scored
        games = pool.loc[fit, "game_id"].unique()
        earlier = pool.loc[pool["fold"] < 4, "game_id"].unique()
        assert len(games) == int(np.ceil(p * len(earlier)))
        # the most recent games: every unused earlier game is no later than every used one
        unused = pool.loc[(pool["fold"] < 4) & ~fit, "game_date"]
        if len(unused):
            assert unused.max() <= pool.loc[fit, "game_date"].min()
        sizes.append(set(games))
    assert all(a <= b for a, b in zip(sizes, sizes[1:]))  # nested
    assert sizes[-1] == set(pool.loc[pool["fold"] < 4, "game_id"])


def test_game_bootstrap_matches_paired_comparison():
    from nba_shots.evaluation import paired_comparison

    rng = np.random.default_rng(3)
    n = 400
    games = np.repeat([f"g{i}" for i in range(40)], 10)
    y = rng.integers(0, 2, n)
    a, b = rng.uniform(0.2, 0.6, n), rng.uniform(0.2, 0.6, n)
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "shot_id": [f"s{i}" for i in range(n)],
                    "game_id": games,
                    "cohort": "c",
                    "split": "cv",
                    "y_true": y,
                    "model": m,
                    "p_make": p,
                    "status": "ok",
                }
            )
            for m, p in [("base", a), ("cand", b)]
        ]
    )
    ref = paired_comparison(frame, "base", "cand")
    d, lo, hi = sv2.game_bootstrap((b - y) ** 2 - (a - y) ** 2, games)
    assert d == pytest.approx(ref["brier_delta_candidate_minus_baseline"])
    assert [lo, hi] == pytest.approx(ref["brier_delta_95pct_interval"])


def test_pooled_inverse_variance():
    out = sv2.pooled([(-0.003, 0.001), (-0.001, 0.001)])
    assert out["delta"] == pytest.approx(-0.002)
    assert out["se"] == pytest.approx(0.001 / np.sqrt(2))
