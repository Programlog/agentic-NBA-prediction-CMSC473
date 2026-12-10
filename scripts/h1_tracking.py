"""Tracking-style box features, as fixed in docs/h1_tracking_features.md (development only).

    python scripts/h1_tracking.py build   # features from frames <= release (no outcomes)
    python scripts/h1_tracking.py dev     # forward-only CV, decision rule, leak checks

Reuses round 4's guards (no test rows), cached release frames and forward-only CV.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nba_shots import basketevent as be
from nba_shots import models
from nba_shots.common import write_json
from scripts import h1_round4 as r4

WORK = Path("artifacts/h1_tracking")
REPORT = Path("reports/basketevent_h1_tracking")
TRACKING = [
    "touch_s",
    "touch_truncated",
    "box_dribbles",
    "catch_and_shoot",
    "def_min_1s_bh",
    "def_mean_1s_bh",
    "second_def_bh",
    "shooter_move_1s_bh",
]
WINDOW = 25  # 1 s
GAP = 3  # possession bridges gaps of up to 3 frames
MID = 0.6  # dribble threshold: shooter box top + 0.6 h


def possession(shooter: np.ndarray, ball: np.ndarray, r: int) -> np.ndarray:
    """Per frame <= r: True if the ball is in the shooter's possession zone (NaN -> False)."""
    s, b = shooter[: r + 1], ball[: r + 1]
    x, y, w, h = s.T
    bx, by = be._centre(b).T
    with np.errstate(invalid="ignore"):
        return (bx > x - 0.5 * w) & (bx < x + 1.5 * w) & (by > y - 0.25 * h) & (by < y + 1.1 * h)


def tracking_features(
    shooter: np.ndarray, ball: np.ndarray, others: list[tuple[np.ndarray, bool]], r: int
) -> dict:
    """The eight tracking-style features at release r; every track is cut at r first."""
    shooter, ball = shooter[: r + 1], ball[: r + 1]
    others = [(t[: r + 1], o) for t, o in others]
    out = {name: np.nan for name in TRACKING}
    stance = be._stance(shooter, r)
    h = np.nanmedian(stance[:, 3]) if np.isfinite(stance).any() else np.nanmedian(shooter[:r, 3])
    if not np.isfinite(h) or h <= 0:
        return out

    # Possession walked back from r, bridging short gaps.
    held = possession(shooter, ball, r)
    start, gap = r, 0
    for t in range(r, -1, -1):
        if held[t]:
            start, gap = t, 0
        else:
            gap += 1
            if gap > GAP:
                break
    truncated = start <= GAP  # reached the start of the clip
    out["touch_s"] = (r - start) / be.FPS
    out["touch_truncated"] = float(truncated)
    # Dribbles: the ball drops below mid-height and comes back, within the possession.
    by = be._centre(ball)[:, 1]
    mid = shooter[:, 1] + MID * shooter[:, 3]
    with np.errstate(invalid="ignore"):
        low = by[start : r + 1] > mid[start : r + 1]
    finite = np.isfinite(by[start : r + 1]) & np.isfinite(mid[start : r + 1])
    states = low[finite].astype(int)
    out["box_dribbles"] = float((np.diff(states) == -1).sum()) if len(states) > 1 else 0.0
    out["catch_and_shoot"] = float(
        out["touch_s"] <= 1.0 and out["box_dribbles"] == 0 and not truncated
    )

    # Defence over the last second.
    opponents = [t for t, o in others if o]
    if opponents:
        lo = max(0, r - WINDOW)
        nearest = []
        for t in range(lo, r + 1):
            if not np.isfinite(shooter[t]).all():
                continue
            d = [be._court_distance(be._at(o, t), shooter[t], h) for o in opponents]
            d = [v for v in d if np.isfinite(v)]
            if d:
                nearest.append(min(d))
        if nearest:
            out["def_min_1s_bh"] = float(min(nearest))
            out["def_mean_1s_bh"] = float(np.mean(nearest))
        at_r = sorted(
            v
            for v in (be._court_distance(be._at(o, r), shooter[r], h) for o in opponents)
            if np.isfinite(v)
        )
        if len(at_r) >= 2:
            out["second_def_bh"] = float(at_r[1])

    # Shooter's own movement over the last second, camera-corrected.
    p = r - WINDOW
    if p >= 0 and np.isfinite(shooter[p]).all() and np.isfinite(shooter[r]).all():
        moves = [be._feet(be._at(t, r)) - be._feet(be._at(t, p)) for t, _ in others]
        moves = [m for m in moves if np.isfinite(m).all()]
        if moves:
            own = be._feet(shooter[r]) - be._feet(shooter[p])
            rel = own - np.median(moves, axis=0)
            out["shooter_move_1s_bh"] = float(np.hypot(rel[0], rel[1] * be.DEPTH_STRETCH) / h)
    return out


def build() -> pd.DataFrame:
    """Tracking features for every development shot, computed once and cached in ``WORK``."""
    path = WORK / "tracking.parquet"
    if path.exists():
        return pd.read_parquet(path).rename(columns={"dribbles": "box_dribbles"})
    shots = r4.dev_shots()
    labels = r4.DevLabels(set(shots["game_id"]))
    feats = pd.read_parquet(r4.COHORT / "box_features.parquet")
    cohort = models.select_shots(
        shots.merge(feats[["shot_id", "clip", "release_frame"]], on="shot_id"), r4.CONFIG
    )
    rows = []
    for i, (game, part) in enumerate(cohort.groupby("game_id")):
        clips = labels(game)
        for row in part.itertuples():
            clip = clips[row.clip]
            key = r4.shooter_keys(clip)[0]
            team = clip[key].get("jersey_color")
            others = [
                (
                    be.steady_causal(be.boxes(v)),
                    team is not None and v.get("jersey_color") not in (None, team),
                )
                for k, v in clip.items()
                if k not in (key, "ball") and isinstance(v, dict)
            ]
            rows.append(
                {
                    "shot_id": row.shot_id,
                    **tracking_features(
                        be.steady_causal(be.boxes(clip[key])),
                        be.boxes(clip.get("ball") or {}),
                        others,
                        int(row.release_frame),
                    ),
                }
            )
        print(f"{i + 1}/{cohort.game_id.nunique()} {game}", flush=True)
    table = pd.DataFrame(rows)
    WORK.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


def summary_table(table: pd.DataFrame) -> dict:
    """``describe()`` statistics for each tracking feature."""
    return {c: table[c].describe().to_dict() for c in TRACKING}


def dev() -> None:
    """Development CV: compare designs with and without the tracking features (forward-only folds)
    and
    write the comparison table and summary to ``REPORT``.
    """
    table = build()
    REPORT.mkdir(parents=True, exist_ok=True)
    print(table[TRACKING].describe().round(3).to_string())
    r4.allow(TRACKING)
    r4.WORK = WORK  # cache this study's CV runs separately
    cohort4 = pd.read_parquet(r4.WORK.parent / "h1_round4" / "cohort.parquet")
    pool = r4.dev_pool(cohort4).merge(table, on="shot_id", how="left", validate="one_to_one")
    old = r4.with_boxes(pool, "old")
    designs = {
        "B": None,
        "C7": r4.SEVEN,
        "BT": TRACKING,
        "C7T": [*r4.SEVEN, *TRACKING],
    }
    runs = {n: r4.cv_predictions(old, n, box, True) for n, box in designs.items()}

    info = cohort4.set_index("shot_id")
    agree = set(info.index[info["k2_release_frame"].eq(info["k7c_release_frame"])])
    single = set(info.index[info["k2_episodes"].le(1)])
    rows = []
    for label, cand, base, rule in [
        ("C7T - B (main)", "C7T", "B", True),
        ("BT - B", "BT", "B", False),
        ("C7T - C7 (T's own effect)", "C7T", "C7", True),
        ("C7 - B (reference)", "C7", "B", False),
    ]:
        mc, mb = r4.seed_mean(runs[cand]), r4.seed_mean(runs[base])
        c = r4.compare(mc, mb)
        seeds = r4.per_seed_gains(runs[cand], runs[base])
        row = {
            "comparison": label,
            **c,
            "seeds_positive": sum(g > 0 for g in seeds),
            "gain_per_seed": seeds,
            "brier_candidate": r4._brier(runs[cand]),
            "brier_baseline": r4._brier(runs[base]),
        }
        for name, ids in [("agree", agree), ("single", single)]:
            s = r4.compare(mc[mc.shot_id.isin(ids)], mb[mb.shot_id.isin(ids)])
            row.update(
                {
                    f"{name}_delta": s["delta"],
                    f"{name}_lo": s["lo"],
                    f"{name}_hi": s["hi"],
                    f"{name}_shots": s["shots"],
                }
            )
        if rule:
            row["kept_by_rule"] = bool(-c["delta"] > c["se"] and row["seeds_positive"] >= 5)
            row["leak_checks_pass"] = bool(row["agree_delta"] < 0 and row["single_delta"] < 0)
        rows.append(row)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(REPORT / "comparisons.csv", index=False)

    y = pool[["shot_id", "y_true"]].merge(table, on="shot_id")
    by_cs = y.groupby("catch_and_shoot").y_true.agg(["size", "mean"]).reset_index()
    by_drib = y.assign(d=y.box_dribbles.clip(upper=4)).groupby("d").y_true.agg(["size", "mean"])
    write_json(
        REPORT / "summary.json",
        r4.clean(
            {
                "protocol": "docs/h1_tracking_features.md",
                "seeds": r4.SEEDS,
                "comparisons": rows,
                "feature_summary": summary_table(table),
                "make_rate_by_catch_and_shoot": by_cs.to_dict(orient="records"),
                "make_rate_by_dribbles": by_drib.reset_index().to_dict(orient="records"),
                "test_split_scored": False,
            }
        ),
    )
    print(by_cs.to_string())
    print(by_drib.to_string())


# ---------------------------------------------------------------- window-safe check (addendum)

BACK = 75  # 3 s
SAFE_POSSESSION = ["touch_s3", "box_dribbles3", "catch_and_shoot3"]
T3 = [*SAFE_POSSESSION, "def_min_1s_bh", "def_mean_1s_bh", "second_def_bh", "shooter_move_1s_bh"]


def window_possession(shooter: np.ndarray, ball: np.ndarray, r: int, back: int = BACK) -> dict:
    """Possession features that never look further back than r - back."""
    held = possession(shooter, ball, r)
    lo = max(0, r - back)
    start, gap = r, 0
    for t in range(r, lo - 1, -1):
        if held[t]:
            start, gap = t, 0
        else:
            gap += 1
            if gap > GAP:
                break
    by = be._centre(ball[: r + 1])[:, 1]
    mid = shooter[: r + 1, 1] + MID * shooter[: r + 1, 3]
    with np.errstate(invalid="ignore"):
        low = by[start : r + 1] > mid[start : r + 1]
    finite = np.isfinite(by[start : r + 1]) & np.isfinite(mid[start : r + 1])
    states = low[finite].astype(int)
    dribbles = float((np.diff(states) == -1).sum()) if len(states) > 1 else 0.0
    touch = (r - start) / be.FPS
    return {
        "touch_s3": touch,
        "box_dribbles3": dribbles,
        "catch_and_shoot3": float(touch <= 1.0 and dribbles == 0),
    }


def build_safe() -> pd.DataFrame:
    """Window-safe possession features (never looking back more than ``BACK`` frames before release)
    for every development shot, cached in ``WORK/tracking_safe.parquet``.
    """
    path = WORK / "tracking_safe.parquet"
    if path.exists():
        return pd.read_parquet(path)
    shots = r4.dev_shots()
    labels = r4.DevLabels(set(shots["game_id"]))
    feats = pd.read_parquet(r4.COHORT / "box_features.parquet")
    cohort = models.select_shots(
        shots.merge(feats[["shot_id", "clip", "release_frame"]], on="shot_id"), r4.CONFIG
    )
    rows = []
    for i, (game, part) in enumerate(cohort.groupby("game_id")):
        clips = labels(game)
        for row in part.itertuples():
            clip = clips[row.clip]
            key = r4.shooter_keys(clip)[0]
            r = int(row.release_frame)
            rows.append(
                {
                    "shot_id": row.shot_id,
                    "release_frame": r,
                    **window_possession(
                        be.steady_causal(be.boxes(clip[key])), be.boxes(clip.get("ball") or {}), r
                    ),
                }
            )
        print(f"{i + 1}/{cohort.game_id.nunique()} {game}", flush=True)
    table = pd.DataFrame(rows)
    table.to_parquet(path, index=False)
    return table


def safe() -> None:
    """Repeat the development comparison on the window-safe features and subset, and record whether
    a
    tracking gain is established.
    """
    first = build()
    table = build_safe()
    r4.allow([*T3, *TRACKING])
    r4.WORK = WORK
    cohort4 = pd.read_parquet(Path("artifacts/h1_round4/cohort.parquet"))
    pool = r4.dev_pool(cohort4)
    pool = pool.merge(first, on="shot_id", validate="one_to_one").merge(
        table, on="shot_id", validate="one_to_one"
    )
    sub = pool.loc[pool["release_frame"].ge(BACK)]
    print(f"window-safe subset: {len(sub)} of {len(pool)} shots", flush=True)
    runs = {
        "B_safe": r4.cv_predictions(sub, "B_safe", None, True),
        "BT3_safe": r4.cv_predictions(sub, "BT3_safe", T3, True),
        "BT_safe": r4.cv_predictions(sub, "BT_safe", TRACKING, True),
    }
    rows = []
    for label, cand in [
        ("B + T3 - B (window-safe; decides)", "BT3_safe"),
        ("B + T - B (same subset)", "BT_safe"),
    ]:
        c = r4.compare(r4.seed_mean(runs[cand]), r4.seed_mean(runs["B_safe"]))
        seeds = r4.per_seed_gains(runs[cand], runs["B_safe"])
        rows.append(
            {
                "comparison": label,
                **c,
                "seeds_positive": sum(g > 0 for g in seeds),
                "gain_per_seed": seeds,
                "brier_candidate": r4._brier(runs[cand]),
                "brier_baseline": r4._brier(runs["B_safe"]),
            }
        )
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    decide = rows[0]
    verdict = bool(decide["hi"] < 0 and decide["seeds_positive"] >= 5)
    y = sub[["y_true", *SAFE_POSSESSION]]
    write_json(
        REPORT / "window_safe.json",
        r4.clean(
            {
                "protocol": "docs/h1_tracking_features.md (addendum)",
                "subset_shots": len(sub),
                "pool_shots": len(pool),
                "make_rate_subset": float(sub["y_true"].mean()),
                "make_rate_excluded": float(
                    pool.loc[pool["release_frame"].lt(BACK), "y_true"].mean()
                ),
                "release_frame_median_by_outcome": pool.groupby("y_true")["release_frame"]
                .median()
                .to_dict(),
                "comparisons": rows,
                "tracking_gain_established": verdict,
                "make_rate_by_catch_and_shoot3": y.groupby("catch_and_shoot3")["y_true"]
                .agg(["size", "mean"])
                .reset_index()
                .to_dict(orient="records"),
                "make_rate_by_dribbles3": y.assign(d=y["box_dribbles3"].clip(upper=3))
                .groupby("d")["y_true"]
                .agg(["size", "mean"])
                .reset_index()
                .to_dict(orient="records"),
            }
        ),
    )
    print("tracking gain established:", verdict)


# ---------------------------------------------------------------- the one-time test scoring


def shot_features(clip: dict, release: int) -> dict:
    """T and T3 for one clip at release `release` (frames <= release only)."""
    key = r4.shooter_keys(clip)[0]
    team = clip[key].get("jersey_color")
    shooter = be.steady_causal(be.boxes(clip[key]))
    ball = be.boxes(clip.get("ball") or {})
    others = [
        (
            be.steady_causal(be.boxes(v)),
            team is not None and v.get("jersey_color") not in (None, team),
        )
        for k, v in clip.items()
        if k not in (key, "ball") and isinstance(v, dict)
    ]
    return {
        **tracking_features(shooter, ball, others, release),
        **window_possession(shooter, ball, release),
    }


def final() -> None:
    """Test stage, run once: score the chosen tracking design on the test split over all seeds and
    write predictions and ``summary.json`` to ``REPORT/test``.
    """
    import gzip
    import json

    out = REPORT / "test"
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; the test split is scored once")
    r4.allow([*T3, *TRACKING])
    shots = pd.read_parquet(r4.COHORT / "shots.parquet")
    models.validate_splits(shots)
    feats = pd.read_parquet(r4.COHORT / "box_features.parquet")
    shots = models.select_shots(
        shots.merge(
            feats[["shot_id", "clip", "release_frame"]], on="shot_id", validate="one_to_one"
        ),
        r4.CONFIG,
    )
    # Development features come from the cached build; test features are computed now.
    dev_t = (
        build()
        .merge(build_safe(), on="shot_id", validate="one_to_one")
        .drop(columns="release_frame")
    )
    test_rows = shots.loc[shots["split"].eq("test")]
    rows = []
    for game, part in test_rows.groupby("game_id"):
        with gzip.open(r4.LABELS / f"{game}_labels.json.gz", "rt") as stream:
            clips = json.load(stream)
        for row in part.itertuples():
            rows.append(
                {"shot_id": row.shot_id, **shot_features(clips[row.clip], int(row.release_frame))}
            )
    test_t = pd.DataFrame(rows)
    table = pd.concat([dev_t, test_t[dev_t.columns]], ignore_index=True)
    shots = shots.merge(table, on="shot_id", how="left", validate="one_to_one")
    train, test = shots.loc[shots["split"].eq("train")], shots.loc[shots["split"].eq("test")]
    if train[T3].isna().all().any() or test[T3].isna().all().any():
        raise ValueError("a T3 feature is empty in train or test")
    lineup = [
        ("plain", None, False),
        ("bt3", T3, False),
        ("bt", TRACKING, False),
        ("plain_safe", None, True),
        ("bt3_safe", T3, True),
    ]
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for seed in r4.SEEDS:
        for name, box, safe_only in lineup:
            fit, held = (train, test)
            if safe_only:
                fit, held = (
                    train.loc[train.release_frame.ge(BACK)],
                    test.loc[test.release_frame.ge(BACK)],
                )
            p = r4.fit_predict(fit, held, box, seed)
            frames.append(held[r4.ID].assign(model=name, seed=seed, p_make=p, status="ok"))
        print(f"seed {seed} done", flush=True)
    preds = pd.concat(frames, ignore_index=True)
    preds.to_csv(out / "test_predictions_by_seed.csv", index=False)
    mean = r4.seed_mean(preds)
    mean.to_csv(out / "test_predictions_seed_mean.csv", index=False)

    def pair(cand, base):
        c = r4.compare(mean.loc[mean.model.eq(cand)], mean.loc[mean.model.eq(base)])
        per_seed = [
            r4.compare(
                preds[preds.model.eq(cand) & preds.seed.eq(s)],
                preds[preds.model.eq(base) & preds.seed.eq(s)],
            )["delta"]
            for s in r4.SEEDS
        ]
        return {**c, "per_seed": per_seed, "seeds_better": sum(d < 0 for d in per_seed)}

    result = {
        "protocol": "docs/h1_tracking_features.md (test scoring)",
        "seeds": r4.SEEDS,
        "fit_on": "training games only",
        "train_shots": len(train),
        "test_shots": len(test),
        "test_games": int(test["game_id"].nunique()),
        "test_window_safe_shots": int(test.release_frame.ge(BACK).sum()),
        "brier": {m: float(((g.p_make - g.y_true) ** 2).mean()) for m, g in mean.groupby("model")},
        "primary_bt3_minus_plain": pair("bt3", "plain"),
        "secondary": {
            "bt3_minus_plain_window_safe": pair("bt3_safe", "plain_safe"),
            "bt_minus_plain": pair("bt", "plain"),
        },
        "references": {
            "frozen_h1_d0": {"delta": -0.00067, "lo": -0.00237, "hi": 0.00096},
            "round3_p0": {"delta": -0.00080, "lo": -0.00254, "hi": 0.00079},
        },
    }
    write_json(out / "summary.json", r4.clean(result))
    print(json.dumps(r4.clean(result), indent=1))


if __name__ == "__main__":
    {"build": build, "dev": dev, "safe": safe, "final": final}[sys.argv[1]]()
