"""Unit tests for H1 causal feature extraction and evaluation safeguards.

Checks causal trajectory filtering, bounded release-detection lookahead,
pre-release feature isolation, compatibility with existing detector settings,
chronological evaluation folds, and exclusion of held-out test data.

Usage:
    uv run --all-extras python -m pytest tests/test_h1_round4.py -q
"""

import json

import numpy as np
import pandas as pd
import pytest

from nba_shots import basketevent as be
from scripts import h1_round4 as r4

FRAMES, RELEASE = 60, 40


def shot_clip(seed=0, frames=FRAMES, release=RELEASE, glitches=()):
    """Shooter holding the ball until `release`, then the ball climbs; two opponents, one mate."""
    rng = np.random.default_rng(seed)

    def player(x, colour):
        traj = []
        for i in range(frames):
            h = 100.0 + rng.normal(0, 2)
            if i in glitches:
                h = 10.0
            traj.append([x + i * 0.5 + rng.normal(0, 1), 200.0 + rng.normal(0, 1), 40.0, h])
        return {"trajectory": traj, "jersey_color": colour}

    ball = []
    for i in range(frames):
        y = 230.0 if i <= release else 160.0 - 30.0 * (i - release - 1)
        ball.append([100.0 + i * 0.5, y, 10.0, 10.0])
    shooter = player(90.0, "white")
    shooter["event"] = {
        "actionType": "Made Shot",
        "period": 1,
        "clock": "PT10M",
        "description": "x",
    }
    return {
        "p1": shooter,
        "p2": player(150.0, "red"),
        "p3": player(260.0, "red"),
        "p4": player(320.0, "white"),
        "p5": player(30.0, "red"),
        "ball": {"trajectory": ball},
    }


# ---------------------------------------------------------------- causal steady


def test_steady_causal_never_reads_frames_after_its_index():
    rng = np.random.default_rng(3)
    track = np.column_stack(
        [rng.normal(100, 5, 80), rng.normal(100, 5, 80), np.full(80, 40.0), rng.normal(100, 3, 80)]
    )
    track[[5, 20, 21, 50]] = [0, 0, 40, 9]  # glitches
    track[[30, 31]] = np.nan
    full = be.steady_causal(track)
    for i in range(len(track)):
        prefix = be.steady_causal(track[: i + 1])
        np.testing.assert_array_equal(prefix[i], full[i])
        future = track.copy()
        future[i + 1 :, 3] = rng.uniform(1, 1000, len(track) - i - 1)  # rewrite the future
        np.testing.assert_array_equal(be.steady_causal(future)[: i + 1], full[: i + 1])


def test_steady_causal_blanks_glitches_against_the_past():
    track = np.array([[0, 0, 4, 100.0]] * 10 + [[0, 0, 4, 10.0]] + [[0, 0, 4, 100.0]] * 3)
    out = be.steady_causal(track)
    assert np.isnan(out[10]).all()
    assert np.isfinite(out[np.r_[0:10, 11:14]]).all()


# ---------------------------------------------------------------- detector


def test_lookahead_seven_last_is_the_current_detector():
    for seed in range(5):
        clip = shot_clip(seed)
        shooter, ball = be.steady(be.boxes(clip["p1"])), be.boxes(clip["ball"])
        assert be.release_frame_lookahead(shooter, ball, 7, "last") == be.release_frame(
            shooter, ball
        )


def test_k2_detects_release_and_reads_at_most_two_frames_ahead():
    clip = shot_clip()
    shooter, ball = be.steady_causal(be.boxes(clip["p1"])), be.boxes(clip["ball"])
    assert be.release_frame_lookahead(shooter, ball, 2) == RELEASE
    # Frames beyond r + 2 cannot affect whether r is a candidate.
    later = ball.copy()
    later[RELEASE + 3 :] = np.nan
    assert RELEASE in be.release_candidates(shooter, later, 2)
    with pytest.raises(ValueError):
        be.release_candidates(shooter, ball, 0)


def test_candidate_episodes():
    assert be.candidate_episodes([]) == 0
    assert be.candidate_episodes([3, 4, 5, 14]) == 1
    assert be.candidate_episodes([3, 4, 5, 16, 40]) == 3


# ---------------------------------------------------------------- features <= release


def test_pre_release_features_ignore_every_frame_after_release():
    clip = shot_clip()
    shooter = be.steady_causal(be.boxes(clip["p1"]))
    ball = be.boxes(clip["ball"])
    others = [
        (be.steady_causal(be.boxes(clip[k])), clip[k]["jersey_color"] == "red")
        for k in ["p2", "p3", "p4", "p5"]
    ]
    base = be.pre_release_features(shooter, ball, others, RELEASE)
    assert set(base) == set(r4.SEVEN)
    assert np.isfinite(base["release_height_bh"]) and np.isfinite(base["defender_distance_bh"])
    rng = np.random.default_rng(1)

    def scramble(track):
        out = track.copy()
        out[RELEASE + 1 :] = rng.uniform(0, 500, out[RELEASE + 1 :].shape)
        return out

    again = be.pre_release_features(
        scramble(shooter), scramble(ball), [(scramble(t), o) for t, o in others], RELEASE
    )
    assert again == pytest.approx(base, nan_ok=True)


def test_causal_clip_features_unchanged_by_frames_after_lookahead():
    clip = shot_clip()
    base = be.clip_features_causal(clip, "p1", lookahead=2)
    assert base["release_frame"] == RELEASE and base["box_status"] == "ok"
    cut = json.loads(json.dumps(clip))
    for key, entity in cut.items():
        entity["trajectory"] = entity["trajectory"][: RELEASE + 3]
    again = be.clip_features_causal(cut, "p1", lookahead=2)
    assert again == pytest.approx(base, nan_ok=True)


def test_old_settings_reproduce_clip_features():
    """Default behaviour unchanged: K7 with whole-clip steady equals clip_features' seven."""
    for seed in range(3):
        clip = shot_clip(seed, glitches=(7, 8))
        old = be.clip_features(clip, "p1")
        new = be.clip_features_causal(clip, "p1", lookahead=7, causal_filter=False)
        assert new["release_frame"] == old["release_frame"]
        for f in r4.SEVEN:
            assert new[f] == pytest.approx(old[f], nan_ok=True)
        assert "ball_rise_bhps" not in new and "defender_in_front" not in new


def test_pre_release_angle_reads_frames_up_to_release_only():
    clip = shot_clip()
    ball = be.boxes(clip["ball"])
    others = [be.steady_causal(be.boxes(clip[k])) for k in ["p2", "p3", "p4", "p5"]]
    base = r4.pre_release_angle(ball, others, RELEASE, 0.0, 200.0)
    assert base["angle_status"] == "ok"
    scrambled = ball.copy()
    scrambled[RELEASE + 1 :] = 0.0
    assert r4.pre_release_angle(scrambled, others, RELEASE, 0.0, 200.0) == pytest.approx(
        base, nan_ok=True
    )
    assert r4.pre_release_angle(ball, others, RELEASE, 0.0, 50.0)["angle_status"] == "too_close"


# ---------------------------------------------------------------- evaluation guards


def pool(dates_per_fold=2):
    dates = pd.date_range("2025-10-22", periods=r4.FOLDS * dates_per_fold).strftime("%Y-%m-%d")
    frame = pd.DataFrame({"game_date": np.repeat(dates, 3), "split": "cv"})
    frame["fold"] = r4.models.date_folds(frame, r4.FOLDS)
    return frame


def test_forward_folds_never_fit_on_later_dates():
    frame = pool()
    pairs = r4.fold_pairs(frame, forward=True)
    assert len(pairs) == r4.FOLDS - 1
    for fit, held in pairs:
        assert fit.any() and held.any()
        assert frame.loc[fit, "game_date"].max() < frame.loc[held, "game_date"].min()
    standard = r4.fold_pairs(frame, forward=False)
    assert len(standard) == r4.FOLDS
    assert any(
        frame.loc[fit, "game_date"].max() > frame.loc[held, "game_date"].min()
        for fit, held in standard
    )


def test_no_test_rows_are_read(tmp_path):
    shots = pd.DataFrame(
        {
            "shot_id": ["a", "b", "c"],
            "split": ["train", "validation", "test"],
            "game_id": list("xyz"),
        }
    )
    shots.to_parquet(tmp_path / "shots.parquet")
    dev = r4.dev_shots(tmp_path / "shots.parquet")
    assert set(dev["split"]) == {"train", "validation"}
    with pytest.raises(RuntimeError):
        r4.assert_no_test(shots)
    labels = r4.DevLabels({"x", "y"}, root=tmp_path)
    with pytest.raises(RuntimeError):
        labels("z")
