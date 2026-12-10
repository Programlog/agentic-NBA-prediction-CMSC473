"""H1 round 4, as written in docs/h1_round4.md (development games only; no test scoring).

    python scripts/h1_round4.py detect   # causal features, detector table, missingness, angle
    python scripts/h1_round4.py dev      # forward-only CV designs and the old-vs-new grid

Work files (resumable caches) go to artifacts/h1_round4/; summaries and figures to
reports/basketevent_h1_round4/.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nba_shots import basketevent as be
from nba_shots import models
from nba_shots.common import EXTRA_FEATURES, load_config, write_json
from nba_shots.evaluation import paired_comparison

COHORT = Path("data/processed/basketevent_cohort_rebuild")
LABELS = Path("data/basketevent_rebuild/collection/games")
AUDIT = Path("reports/release_audit_50")
WORK = Path("artifacts/h1_round4")
REPORT = Path("reports/basketevent_h1_round4")
CONFIG = load_config("configs/basketevent_h1_final.json")
SEEDS = [42, 1, 2, 3, 4, 5]
FOLDS = 5
DEV_SPLITS = ["train", "validation"]
SEVEN = be.PRE_RELEASE_FEATURES
ANGLE = "release_angle_pre_deg"
ID = ["shot_id", "game_id", "cohort", "split", "y_true"]
# Detector variants for the table (lookahead, selection, causal filter, ball height gate).
VARIANTS = [
    ("K7 last, whole-clip steady (current)", 7, "last", False, None),
    ("K7 last, causal steady", 7, "last", True, None),
    ("K2 last, causal steady (round 4)", 2, "last", True, None),
    ("K1 first, causal steady", 1, "first", True, None),
    ("K2 first, causal steady", 2, "first", True, None),
    ("K3 first, causal steady", 3, "first", True, None),
    ("K7 first, causal steady", 7, "first", True, None),
    ("K2 first, causal, ball above box top", 2, "first", True, 0.0),
    ("K2 first, causal, ball in top 15% of box", 2, "first", True, 0.15),
    ("K2 first, causal, ball in top 35% of box", 2, "first", True, 0.35),
]
# Pre-release angle (docs/h1_round4.md), the pilot's method moved to frames r-4..r.
WINDOW, MIN_COS, MIN_FEET, MIN_OTHERS = 4, 0.7, 8.0, 3


# ---------------------------------------------------------------- guards: no test rows


def dev_shots(path: Path = COHORT / "shots.parquet") -> pd.DataFrame:
    """Development shots only; test rows are filtered out by the parquet reader itself."""
    shots = pd.read_parquet(path, filters=[("split", "in", DEV_SPLITS)])
    assert_no_test(shots)
    return shots


def assert_no_test(frame: pd.DataFrame) -> None:
    """Raise RuntimeError if ``frame`` holds any row outside the development splits."""
    if "split" in frame and not frame["split"].isin([*DEV_SPLITS, "cv"]).all():
        raise RuntimeError("a non-development row was read before any test step")


class DevLabels:
    """Per-game box labels, opened only for development games."""

    def __init__(self, games: set[str], root: Path = LABELS):
        self.games, self.root = set(games), root

    def __call__(self, game: str) -> dict:
        if game not in self.games:
            raise RuntimeError(f"game {game} is not a development game; its labels stay closed")
        with gzip.open(self.root / f"{game}_labels.json.gz", "rt") as stream:
            return json.load(stream)


# ---------------------------------------------------------------- measurement (no outcomes)


def shooter_keys(clip: dict) -> list[str]:
    """Keys of every clip entity whose event is a shot action."""
    return [
        k
        for k, v in clip.items()
        if k != "ball"
        and isinstance(v, dict)
        and isinstance(v.get("event"), dict)
        and v["event"].get("actionType") in be.SHOT_ACTIONS
    ]


def gated(shooter: np.ndarray, ball: np.ndarray, gate: float) -> np.ndarray:
    """Shooter boxes blanked where the ball is not within the top `gate` share of the box."""
    n = min(len(shooter), len(ball))
    out = shooter.copy()
    by = be._centre(ball[:n])[:, 1]
    with np.errstate(invalid="ignore"):
        low = ~(by < shooter[:n, 1] + gate * shooter[:n, 3])
    out[:n][low] = np.nan
    return out


def detect_variants(raw_shooter: np.ndarray, ball: np.ndarray) -> dict:
    """Release frame found by each detector variant in ``VARIANTS`` for one clip."""
    tracks = {False: be.steady(raw_shooter), True: be.steady_causal(raw_shooter)}
    out = {}
    for name, k, select, causal, gate in VARIANTS:
        shooter = tracks[causal] if gate is None else gated(tracks[causal], ball, gate)
        out[name] = be.release_frame_lookahead(shooter, ball, k, select)
    return out


def camera_shift(others: list[np.ndarray], a: int, b: int) -> np.ndarray:
    """Median movement of the other players' feet from frame ``a`` to ``b``, a proxy for camera pan;
    NaN when fewer than ``MIN_OTHERS`` players are tracked in both frames.
    """
    moves = [be._feet(be._at(t, b)) - be._feet(be._at(t, a)) for t in others]
    moves = [m for m in moves if np.isfinite(m).all()]
    return np.median(moves, axis=0) if len(moves) >= MIN_OTHERS else np.full(2, np.nan)


def pre_release_angle(
    ball: np.ndarray, others: list[np.ndarray], r: int, loc_x: float, loc_y: float
) -> dict:
    """Camera-corrected ball direction over r-4..r (frames <= r only), and its two halves."""
    ball = ball[: r + 1]
    others = [t[: r + 1] for t in others]
    distance = np.hypot(loc_x, loc_y) / 10
    cos_phi = abs(loc_y) / np.hypot(loc_x, loc_y) if distance > 0 else 0.0
    out = {"angle_status": "ok", ANGLE: np.nan, "angle_early": np.nan, "angle_late": np.nan}
    if distance < MIN_FEET:
        return {**out, "angle_status": "too_close"}
    if cos_phi < MIN_COS:
        return {**out, "angle_status": "toward_or_away_from_camera"}
    start = r - WINDOW
    if start < 0:
        return {**out, "angle_status": "too_early_in_clip"}
    pos = {
        k: be._centre(be._at(ball, r + k)) - camera_shift(others, start, r + k)
        for k in (-WINDOW, -WINDOW // 2, 0)
    }
    if not np.isfinite(camera_shift(others, start, r)).all():
        return {**out, "angle_status": "no_camera_reference"}

    def angle(a: int, b: int) -> float:
        d = pos[b] - pos[a]
        if not np.isfinite(d).all():
            return np.nan
        return float(np.degrees(np.arctan2(-d[1], abs(d[0]) / cos_phi)))

    out.update(
        {ANGLE: angle(-WINDOW, 0), "angle_early": angle(-WINDOW, -2), "angle_late": angle(-2, 0)}
    )
    if not np.isfinite(out[ANGLE]):
        out["angle_status"] = "ball_missing"
    return out


def shot_record(clip: dict, key: str) -> dict:
    """Everything this round measures for one shot's clip, from boxes only."""
    raw = be.boxes(clip[key])
    ball = be.boxes(clip.get("ball") or {})
    rec = detect_variants(raw, ball)
    causal = be.clip_features_causal(clip, key, lookahead=2)
    rec.update({f"k2_{c}": causal[c] for c in [*SEVEN, "release_frame", "episodes", "box_status"]})
    k7 = be.clip_features_causal(clip, key, lookahead=7)
    rec.update({f"k7c_{c}": k7[c] for c in [*SEVEN, "release_frame", "box_status"]})
    old = be.clip_features_causal(clip, key, lookahead=7, causal_filter=False)
    rec.update({f"old_{c}": old[c] for c in [*SEVEN, "release_frame"]})
    shooter = be.steady_causal(raw)
    found = be.release_candidates(shooter, ball, 2)
    r = causal["release_frame"]
    if r is not None:
        earlier = [k for k in found if k < r]
        ends = [a for a, b in zip(found, found[1:]) if b - a > 10]  # last frame of each episode
        rec["gap_to_previous_episode"] = float(r - ends[-1]) if ends else np.nan
        rec["candidates_before_r"] = len(earlier)
        rec["frames_after_r"] = min(len(raw), len(ball)) - 1 - r
    return rec


def build() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-shot measurements for the cohort, the audit clips, and all dev clip events."""
    paths = [WORK / f"{n}.parquet" for n in ("cohort", "audit", "events")]
    if all(p.exists() for p in paths):
        return tuple(pd.read_parquet(p) for p in paths)
    shots = dev_shots()
    games = set(shots["game_id"])
    labels = DevLabels(games)
    feats = pd.read_parquet(COHORT / "box_features.parquet")
    cohort = shots.merge(feats[["shot_id", "clip", "release_frame", *SEVEN]], on="shot_id")
    cohort = models.select_shots(cohort, CONFIG)
    audit = pd.read_csv(AUDIT / "frozen_sample.csv", dtype={"game_id": str}).merge(
        pd.read_csv(AUDIT / "comparisons.csv"), on="shot_id"
    )
    if not set(audit["game_id"]) <= games:
        raise RuntimeError("an audit clip is outside the development games")
    rows, audit_rows, events = [], [], []
    for i, game in enumerate(sorted(games)):
        clips = labels(game)
        for row in cohort.loc[cohort["game_id"].eq(game)].itertuples():
            clip = clips[row.clip]
            rec = shot_record(clip, shooter_keys(clip)[0])
            rec.update(
                pre_release_angle(
                    be.boxes(clip.get("ball") or {}),
                    [
                        be.steady_causal(be.boxes(v))
                        for k, v in clip.items()
                        if k not in (shooter_keys(clip)[0], "ball") and isinstance(v, dict)
                    ],
                    rec["k2_release_frame"] if rec["k2_release_frame"] is not None else -1,
                    row.loc_x,
                    row.loc_y,
                )
                if rec["k2_release_frame"] is not None
                else {"angle_status": "no_release", ANGLE: np.nan}
            )
            rows.append({"shot_id": row.shot_id, "cohort_release_frame": row.release_frame, **rec})
        for row in audit.loc[audit["game_id"].eq(game)].itertuples():
            clip = clips[row.source_clip]
            rec = detect_variants(
                be.boxes(clip[json.loads(row.shooter_keys)[0]]), be.boxes(clip["ball"])
            )
            audit_rows.append(
                {
                    "shot_id": row.shot_id,
                    "reference_frame": row.reference_frame,
                    "reference_status": row.reference_status,
                    "scorable": bool(row.scorable),
                    **rec,
                }
            )
        # Every single-shooter clip shot event in this development game (any family).
        for path, clip in sorted(clips.items()):
            keys = shooter_keys(clip)
            events_in_clip = {tuple(clip[k]["event"].get(f) for f in be.EVENT_KEY) for k in keys}
            if len(keys) != 1 or len(events_in_clip) != 1:
                continue
            raw, ball = be.boxes(clip[keys[0]]), be.boxes(clip.get("ball") or {})
            det = detect_variants(raw, ball)
            events.append(
                {
                    "game_id": game,
                    "clip": path,
                    "made": int(clip[keys[0]]["event"]["actionType"] == "Made Shot"),
                    "has_ball": bool(np.isfinite(ball).any()),
                    "k2_found": det["K2 last, causal steady (round 4)"] is not None,
                    "k7_found": det["K7 last, whole-clip steady (current)"] is not None,
                }
            )
        print(f"{i + 1}/{len(games)} {game}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows), pd.DataFrame(audit_rows), pd.DataFrame(events)
    for frame, path in zip(out, paths):
        frame.to_parquet(path, index=False)
    return out


def spearman_ci(a, b, reps=1000, seed=42):
    """Spearman rho with a percentile bootstrap 95% interval: ``(rho, lo, hi)``."""
    from scipy.stats import spearmanr

    rho = float(spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    boot = [
        spearmanr(a[i], b[i]).statistic
        for i in (rng.integers(0, len(a), len(a)) for _ in range(reps))
    ]
    return rho, float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))


def angle_checks(table: pd.DataFrame) -> dict:
    """The pre-registered range and split-half checks (no outcomes)."""
    angles = table[ANGLE].dropna()
    halves = table[["angle_early", "angle_late"]].dropna()
    rho, lo, hi = spearman_ci(halves.angle_early.to_numpy(), halves.angle_late.to_numpy())
    in_range = float(angles.between(20, 75).mean())
    range_ok = bool(40 <= angles.median() <= 60 and in_range >= 0.8)
    reliable = bool(rho >= 0.5 and lo > 0.3)
    return {
        "measured": len(angles),
        "status": table["angle_status"].value_counts().to_dict(),
        "median_deg": float(angles.median()),
        "iqr_deg": [float(angles.quantile(0.25)), float(angles.quantile(0.75))],
        "share_20_to_75": in_range,
        "range_pass": range_ok,
        "split_half": {
            "measured": len(halves),
            "rho": rho,
            "ci": [lo, hi],
            "median_early": float(halves.angle_early.median()),
            "median_late": float(halves.angle_late.median()),
        },
        "reliability_pass": reliable,
        "usable": range_ok and reliable,
    }


def detect() -> None:
    """``detect`` stage: check that the old features reproduce, then write the detector-variant
    table,
    feature missingness, release episodes and the release-angle check to ``REPORT``.
    """
    cohort, audit, events = build()
    shots = dev_shots()
    REPORT.mkdir(parents=True, exist_ok=True)

    # The frozen cohort features must reproduce from the opt-in function with the old settings.
    feats = pd.read_parquet(COHORT / "box_features.parquet").set_index("shot_id")
    check = cohort.set_index("shot_id")
    frame_ok = int((check["old_release_frame"] == check["cohort_release_frame"]).sum())
    diffs = {
        f: float(np.nanmax(np.abs(check[f"old_{f}"] - feats.loc[check.index, f]))) for f in SEVEN
    }
    if frame_ok != len(check) or max(diffs.values()) > 1e-9:
        raise ValueError(f"old pipeline does not reproduce: {frame_ok}/{len(check)} {diffs}")

    variant_rows = []
    scorable = audit.loc[audit["scorable"]]
    for name, k, select, causal, gate in VARIANTS:
        found = cohort[name].notna()
        err = scorable[name] - scorable["reference_frame"]
        variant_rows.append(
            {
                "detector": name,
                "lookahead_frames": k,
                "selection": select,
                "causal_filter": causal,
                "found_rate": float(found.mean()),
                "same_frame_as_cohort": float(
                    (cohort[name] == cohort["cohort_release_frame"]).mean()
                ),
                "within_3_of_cohort": float(
                    ((cohort[name] - cohort["cohort_release_frame"]).abs() <= 3).mean()
                ),
                "audit_scorable": len(scorable),
                "audit_within_3": int((err.abs() <= 3).sum()),
                "audit_early": int((err < -3).sum()),
                "audit_late": int((err > 3).sum()),
                "audit_missing": int(scorable[name].isna().sum()),
            }
        )
    variants = pd.DataFrame(variant_rows)
    variants.to_csv(REPORT / "detector_variants.csv", index=False)

    # Missingness: make rate with and without a detected release, per pipeline.
    y = cohort.merge(shots[["shot_id", "game_id", "y_true"]], on="shot_id")
    miss_rows = []
    for label, column, population in [
        ("old (K7, whole-clip)", "old_release_frame", y),
        ("causal K7", "k7c_release_frame", y),
        ("causal K2 (round 4)", "k2_release_frame", y),
    ]:
        found = population[column].notna()
        miss_rows.append(_miss_row(label, "cohort dev jump shots", found, population["y_true"]))
    ev = events.loc[events["has_ball"]]
    for label, column in [
        ("old (K7, whole-clip)", "k7_found"),
        ("causal K2 (round 4)", "k2_found"),
    ]:
        miss_rows.append(
            _miss_row(label, "all dev clip events with a ball", ev[column], ev["made"])
        )
    missing = pd.DataFrame(miss_rows)
    missing.to_csv(REPORT / "missingness.csv", index=False)

    # Selection check: candidate episodes, by make rate.
    ep = y.assign(episodes=y["k2_episodes"].clip(upper=4))
    episodes = (
        ep.groupby("episodes")
        .agg(shots=("shot_id", "size"), make_rate=("y_true", "mean"))
        .reset_index()
    )
    episodes.to_csv(REPORT / "episodes.csv", index=False)
    selection = {
        "episodes_counts": y["k2_episodes"].value_counts().sort_index().to_dict(),
        "share_two_or_more_episodes": float((y["k2_episodes"] >= 2).mean()),
        "make_rate_one_or_fewer": float(y.loc[y["k2_episodes"] <= 1, "y_true"].mean()),
        "make_rate_two_or_more": float(y.loc[y["k2_episodes"] >= 2, "y_true"].mean()),
        "gap_to_previous_episode_frames": y["gap_to_previous_episode"].describe().to_dict(),
        "frames_after_release": y["frames_after_r"].describe().to_dict(),
        "k2_later_than_old_by_more_than_10": float(
            ((y["k2_release_frame"] - y["old_release_frame"]) > 10).mean()
        ),
        "k2_earlier_than_old_by_more_than_10": float(
            ((y["old_release_frame"] - y["k2_release_frame"]) > 10).mean()
        ),
        "k2_same_as_old": float((y["k2_release_frame"] == y["old_release_frame"]).mean()),
    }
    angle = angle_checks(cohort)
    write_json(
        REPORT / "detect_summary.json",
        clean(
            {
                "protocol": "docs/h1_round4.md",
                "cohort_shots": len(cohort),
                "games": int(y["game_id"].nunique()),
                "old_pipeline_reproduced": {"release_frames": frame_ok, "max_feature_diff": diffs},
                "detector_variants": variant_rows,
                "missingness": miss_rows,
                "selection_check": selection,
                "release_angle_pre": angle,
                "feature_summary": {
                    f: {
                        "old_mean": float(cohort[f"old_{f}"].mean()),
                        "k2_mean": float(cohort[f"k2_{f}"].mean()),
                        "k2_missing": float(cohort[f"k2_{f}"].isna().mean()),
                        "spearman_old_vs_k2": float(
                            cohort[[f"old_{f}", f"k2_{f}"]].corr(method="spearman").iloc[0, 1]
                        ),
                    }
                    for f in SEVEN
                },
            }
        ),
    )
    print(variants.to_string())
    print(missing.to_string())
    print(episodes.to_string())
    print(json.dumps({"selection": selection, "angle": angle}, indent=1, default=str))
    detection_figure(variants)


def clean(value):
    """NaN and numpy scalars to JSON-safe values (NaN becomes null)."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _miss_row(label: str, population: str, found: pd.Series, y: pd.Series) -> dict:
    found, y = found.to_numpy(bool), y.to_numpy()
    return {
        "pipeline": label,
        "population": population,
        "events": len(y),
        "found": int(found.sum()),
        "not_found": int((~found).sum()),
        "make_rate_found": float(y[found].mean()) if found.any() else np.nan,
        "make_rate_not_found": float(y[~found].mean()) if (~found).any() else np.nan,
    }


# ---------------------------------------------------------------- models


def allow(features: list[str]) -> None:
    """Let models.feature_columns accept this round's added box column."""
    EXTRA_FEATURES["boxes"] = EXTRA_FEATURES["boxes"] | set(features)
    models.ALLOWED_FEATURES = models.ALLOWED_FEATURES | set(features)


def fit_predict(fit: pd.DataFrame, held: pd.DataFrame, box: list[str] | None, seed: int):
    """Fit the base (``box`` None) or box model on ``fit`` rows and return probabilities for
    ``held``.
    """
    config = {**CONFIG, "seed": seed, "extra_features": box}
    name, extra = ("xgboost_boxes", "boxes") if box else ("xgboost", None)
    numeric, categorical = models.feature_columns(config, extra)
    features = numeric + categorical
    pipeline = models.make_pipeline(name, config, extra).fit(fit[features], fit["y_true"])
    return pipeline.predict_proba(held[features])[:, 1]


def fold_pairs(pool: pd.DataFrame, forward: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit mask, held mask) per scored block; forward fits only on earlier blocks."""
    fold = pool["fold"].to_numpy()
    return [
        ((fold < k) if forward else (fold != k), fold == k)
        for k in range(1 if forward else 0, FOLDS)
    ]


def cv_predictions(pool: pd.DataFrame, name: str, box, forward: bool) -> pd.DataFrame:
    """Cross-validated predictions of one design for every seed (cached in ``WORK/cv``); ``forward``
    fits each fold only on earlier folds.
    """
    path = WORK / "cv" / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"game_id": str})
    assert_no_test(pool)
    frames = []
    for seed in SEEDS:
        for fit, held in fold_pairs(pool, forward):
            p = fit_predict(pool[fit], pool[held], box, seed)
            frames.append(pool.loc[held, ID].assign(model=name, seed=seed, p_make=p, status="ok"))
    out = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"  {name}: {len(out) // len(SEEDS)} shots per seed", flush=True)
    return out


def seed_mean(frame: pd.DataFrame) -> pd.DataFrame:
    """Average ``p_make`` over seeds for each shot and model."""
    keys = ["shot_id", "game_id", "cohort", "split", "y_true", "model", "status"]
    return frame.groupby(keys, as_index=False)["p_make"].mean()


def compare(candidate: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    """Paired comparison of ``candidate`` against ``baseline``: Brier delta, 95% interval, standard
    error (width / 3.92) and shot and game counts.
    """
    both = pd.concat([baseline.assign(model="baseline"), candidate.assign(model="candidate")])
    c = paired_comparison(both, "baseline", "candidate")
    lo, hi = c["brier_delta_95pct_interval"]
    return {
        "delta": c["brier_delta_candidate_minus_baseline"],
        "lo": lo,
        "hi": hi,
        "se": (hi - lo) / 3.92,
        "shots": c["n_shots"],
        "games": c["n_games"],
    }


def per_seed_gains(new: pd.DataFrame, old: pd.DataFrame) -> list[float]:
    """Brier gain of ``new`` over ``old`` for each seed (positive means ``new`` is better)."""
    gains = []
    for seed in SEEDS:
        a, b = old.loc[old.seed.eq(seed)], new.loc[new.seed.eq(seed)]
        m = a.merge(b, on="shot_id", suffixes=("_old", "_new"))
        y = m["y_true_old"]
        gains.append(float(((m.p_make_old - y) ** 2).mean() - ((m.p_make_new - y) ** 2).mean()))
    return gains


def dev_pool(cohort: pd.DataFrame) -> pd.DataFrame:
    """Development pool with old, K2 and K7c box columns side by side and date-blocked folds.

    Raises ValueError unless it has the expected 7,726 shots.
    """
    shots = dev_shots()
    pool = models.select_shots(shots, CONFIG).assign(split="cv")
    if len(pool) != 7726:
        raise ValueError("unexpected development pool")
    table = cohort[["shot_id", ANGLE, "k2_episodes"]].copy()
    for prefix in ("old", "k2", "k7c"):
        for f in SEVEN:
            table[f"{prefix}__{f}"] = cohort[f"{prefix}_{f}"]
    pool = pool.merge(table, on="shot_id", how="left", validate="one_to_one")
    pool["fold"] = models.date_folds(pool, FOLDS)
    assert_no_test(pool)
    return pool


def with_boxes(pool: pd.DataFrame, prefix: str | None) -> pd.DataFrame:
    """The pool with one pipeline's box features under their standard names."""
    if prefix is None:
        return pool
    return pool.assign(**{f: pool[f"{prefix}__{f}"] for f in SEVEN})


def dev() -> None:
    """``dev`` stage: run the forward-only designs and the old-vs-new grid, check that round 3's P0
    reproduces, and write the comparison table and figures to ``REPORT``.
    """
    cohort, _, _ = build()
    summary = json.loads((REPORT / "detect_summary.json").read_text())
    angle_ok = summary["release_angle_pre"]["usable"]
    allow([ANGLE])
    pool = dev_pool(cohort)
    print(f"development pool: {len(pool)} shots, {pool.game_id.nunique()} games", flush=True)

    designs = {
        # name: (box-feature prefix, box columns, forward)
        "B_fwd": (None, None, True),
        "C7_fwd": ("k2", SEVEN, True),
        "C7K7_fwd": ("k7c", SEVEN, True),
        "C7old_fwd": ("old", SEVEN, True),
        "B_std": (None, None, False),
        "C7_std": ("k2", SEVEN, False),
        "C7old_std": ("old", SEVEN, False),
    }
    if angle_ok:
        designs["CA_fwd"] = ("k2", [*SEVEN, ANGLE], True)
    runs = {
        name: cv_predictions(with_boxes(pool, prefix), name, box, forward)
        for name, (prefix, box, forward) in designs.items()
    }
    single = pool.loc[pool["k2_episodes"].le(1)]
    runs["B_fwd_single"] = cv_predictions(single, "B_fwd_single", None, True)
    runs["C7_fwd_single"] = cv_predictions(with_boxes(single, "k2"), "C7_fwd_single", SEVEN, True)

    # The standard-CV old pipeline must reproduce round 3's P0 (same loop, same seeds).
    p0 = Path("artifacts/h1_round3/cv/P0.csv")
    reproduced = None
    if p0.exists():
        theirs = pd.read_csv(p0, dtype={"game_id": str}).set_index(["shot_id", "seed"]).p_make
        mine = runs["C7old_std"].set_index(["shot_id", "seed"]).p_make
        reproduced = float((mine - theirs.loc[mine.index]).abs().max())
        print(f"reproduces round 3 P0: max |difference| {reproduced:.2e}", flush=True)
        if reproduced > 1e-6:
            raise ValueError("the round's standard CV does not reproduce round 3's P0")

    rows = []
    for label, cand, base, rule, role in [
        ("C7 - B (K2 causal, forward-only)", "C7_fwd", "B_fwd", True, "main"),
        ("CA - C7 (pre-release angle, forward-only)", "CA_fwd", "C7_fwd", True, "main"),
        ("C7-old - B (current pipeline, forward-only)", "C7old_fwd", "B_fwd", False, "grid"),
        ("C7-K7 - B (causal filter, K7, forward-only)", "C7K7_fwd", "B_fwd", False, "grid"),
        ("C7-old - B (current pipeline, standard CV)", "C7old_std", "B_std", False, "grid"),
        ("C7 - B (K2 causal, standard CV)", "C7_std", "B_std", False, "grid"),
        ("C7 - C7-old (pipeline change, forward-only)", "C7_fwd", "C7old_fwd", False, "grid"),
        (
            "C7 - B, single-episode shots (robustness, forward-only)",
            "C7_fwd_single",
            "B_fwd_single",
            False,
            "robustness",
        ),
    ]:
        if cand not in runs:
            rows.append({"comparison": label, "role": role, "note": "not run (angle not usable)"})
            continue
        c = compare(seed_mean(runs[cand]), seed_mean(runs[base]))
        seeds = per_seed_gains(runs[cand], runs[base])
        row = {
            "comparison": label,
            "role": role,
            "candidate": cand,
            "baseline": base,
            **c,
            "gain": -c["delta"],
            "seeds_positive": sum(g > 0 for g in seeds),
            "gain_per_seed": seeds,
            "brier_candidate": _brier(runs[cand]),
            "brier_baseline": _brier(runs[base]),
        }
        if rule:
            row["kept"] = bool(-c["delta"] > c["se"] and row["seeds_positive"] >= 5)
        rows.append(row)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "comparisons.csv", index=False)
    folds = [
        {
            "fold": int(k),
            "date_min": g["game_date"].min(),
            "date_max": g["game_date"].max(),
            "games": int(g["game_id"].nunique()),
            "shots": len(g),
        }
        for k, g in pool.groupby("fold")
    ]
    write_json(
        REPORT / "summary.json",
        clean(
            {
                "protocol": "docs/h1_round4.md",
                "seeds": SEEDS,
                "folds": folds,
                "forward_scored_blocks": [1, 2, 3, 4],
                "pool_shots": len(pool),
                "pool_games": int(pool["game_id"].nunique()),
                "single_episode_shots": len(single),
                "single_episode_games": int(single["game_id"].nunique()),
                "release_angle_usable": angle_ok,
                "round3_p0_reproduced_max_abs_diff": reproduced,
                "comparisons": rows,
                "test_split_scored": False,
                "detect": summary,
            }
        ),
    )
    effect_figure(table)


def _brier(frame: pd.DataFrame) -> float:
    m = seed_mean(frame)
    return float(((m.p_make - m.y_true) ** 2).mean())


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def effect_figure(table: pd.DataFrame) -> None:
    """Plot each comparison's Brier delta and 95% interval to ``effect_intervals.png``."""
    plt = _plt()
    t = table.dropna(subset=["delta"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(t) + 1.2), dpi=200)
    colours = {"main": "#2a78d6", "grid": "#7d7c78", "robustness": "#d9822b"}
    for i, row in enumerate(t.itertuples()):
        c = colours[row.role]
        ax.plot([row.lo, row.hi], [i, i], color=c, linewidth=2)
        ax.plot(row.delta, i, "o", color=c, markersize=5)
    ax.axvline(0, color="#0b0b0b", linewidth=0.8)
    ax.set_yticks(range(len(t)), t["comparison"], fontsize=7.5)
    ax.set_xlabel(
        "Brier difference, candidate - baseline (negative = candidate better)", fontsize=8
    )
    ax.tick_params(axis="x", labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        "H1 round 4: development effects, 95% game-bootstrap intervals", loc="left", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(REPORT / "effect_intervals.png")


def detection_figure(variants: pd.DataFrame) -> None:
    """Plot each detector variant's found rate, agreement with the cohort release and blind-audit
    accuracy to ``detection_by_k.png``.
    """
    plt = _plt()
    v = variants.iloc[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200, sharey=True)
    y = range(len(v))
    a.barh(y, v["found_rate"], color="#2a78d6")
    a.barh(y, v["within_3_of_cohort"], color="#9ec5f0", height=0.45)
    a.set_xlim(0, 1)
    a.set_title("Found (dark) / within 3 frames of cohort release (light)", loc="left", fontsize=8)
    b.barh(y, v["audit_within_3"] / v["audit_scorable"], color="#d9822b")
    b.set_xlim(0, 1)
    b.set_title("Blind audit: within 3 frames of reference (of 43)", loc="left", fontsize=8)
    a.set_yticks(list(y), v["detector"], fontsize=7)
    for ax in (a, b):
        ax.tick_params(axis="x", labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(
        "Release detection by lookahead K and selection (development jump shots)",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(REPORT / "detection_by_k.png")


def explore() -> None:
    """Exploratory, after dev (no refits): where the forward-only C7 gain comes from."""
    cohort, _, _ = build()
    runs = {
        n: seed_mean(pd.read_csv(WORK / "cv" / f"{n}.csv", dtype={"game_id": str}))
        for n in ["B_fwd", "C7_fwd", "C7old_fwd"]
    }
    info = cohort.set_index("shot_id")
    same = info["k2_release_frame"].eq(info["old_release_frame"])
    later = (info["k2_release_frame"] - info["old_release_frame"]).gt(10)
    groups = {
        "K2 release = old release": same,
        "K2 release differs from old": ~same,
        "K2 release > 10 frames later than old": later,
        "one or no episode": info["k2_episodes"].le(1),
        "two or more episodes": info["k2_episodes"].ge(2),
    }
    shots = dev_shots()[["shot_id", "y_true"]].set_index("shot_id")
    rows = []
    for label, mask in groups.items():
        ids = set(mask[mask].index)
        part = {n: r.loc[r.shot_id.isin(ids)] for n, r in runs.items()}
        scored = part["B_fwd"]["shot_id"]
        for cand, base in [("C7_fwd", "B_fwd"), ("C7old_fwd", "B_fwd"), ("C7_fwd", "C7old_fwd")]:
            c = compare(part[cand], part[base])
            rows.append(
                {
                    "subgroup": label,
                    "comparison": f"{cand} - {base}",
                    "make_rate": float(shots.loc[scored, "y_true"].mean()),
                    **c,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "exploratory_subgroups.csv", index=False)
    print(table.round(5).to_string())


if __name__ == "__main__":
    {"detect": detect, "dev": dev, "explore": explore}[sys.argv[1]]()
