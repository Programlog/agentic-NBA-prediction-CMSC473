"""Unit tests for the game-clustered bootstrap in scripts/h1_explain.py."""

import pandas as pd
import pytest

from scripts import h1_explain as explain


def shots(rates_by_game):
    rows = []
    for game, (makes, attempts) in rates_by_game.items():
        rows += [{"game_id": game, "y_true": int(i < makes)} for i in range(attempts)]
    return pd.DataFrame(rows)


def test_game_bootstrap_interval_contains_pooled_rate():
    part = shots({"a": (3, 10), "b": (5, 10), "c": (7, 10)})
    lo, hi = explain.game_bootstrap(part, reps=500)
    assert lo <= 0.5 <= hi
    assert 0.3 <= lo and hi <= 0.7


def test_game_bootstrap_is_degenerate_when_games_agree():
    lo, hi = explain.game_bootstrap(shots({"a": (2, 4), "b": (1, 2)}), reps=100)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)


def test_game_bootstrap_is_reproducible_for_a_seed():
    part = shots({"a": (1, 5), "b": (4, 5), "c": (2, 5)})
    assert explain.game_bootstrap(part, seed=3) == explain.game_bootstrap(part, seed=3)
