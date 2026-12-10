"""H1 round 3, as written in docs/h1_round3.md.

    python scripts/h1_round3.py dev     # development cross-validation; never reads the test split
    python scripts/h1_round3.py final   # the single test scoring, after the design is frozen

Work files (resumable caches) go to artifacts/h1_round3/; summaries to
reports/basketevent_h1_round3/.
"""

from __future__ import annotations

import gzip
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nba_shots import basketevent as be
from nba_shots import models
from nba_shots.common import BOX_FEATURES, EXTRA_FEATURES, load_config, write_json
from nba_shots.evaluation import paired_comparison

COHORT = Path("data/processed/basketevent_cohort_rebuild")
LABELS = Path("data/basketevent_rebuild/collection/games")
WORK = Path("artifacts/h1_round3")
REPORT = Path("reports/basketevent_h1_round3")
CONFIG = load_config("configs/basketevent_h1_final.json")
SEEDS = [42, 1, 2, 3, 4, 5]
OUTER, INNER = 5, 4

POST_RELEASE = {"ball_rise_bhps", "defender_in_front"}
BOXES_NINE = sorted(BOX_FEATURES)
BOXES_SEVEN = sorted(BOX_FEATURES - POST_RELEASE)
QUALITY = ["q_ball_frames", "q_shooter_frames", "q_unit_ratio", "q_shooter_px"]
SPLITS = [
    "release_height_bh_2pt",
    "release_height_bh_3pt",
    "defender_distance_bh_2pt",
    "defender_distance_bh_3pt",
]
GRID = [
    {"max_depth": d, "min_child_weight": m, "n_estimators": n}
    for d, m, n in itertools.product([2, 3, 4], [10, 50, 100], [100, 200, 400])
]
ID = ["shot_id", "game_id", "cohort", "split", "y_true"]


# ---------------------------------------------------------------- features (no outcomes)


def quality_features(clip: dict, shooter_key: str, r: int) -> dict:
    """How trustworthy a shot's boxes are, from frames at or before the release frame r only."""
    shooter = be.steady(be.boxes(clip[shooter_key]))
    ball = be.boxes(clip.get("ball") or {})
    ball_window = ball[max(0, r - 7) : r + 1]
    shooter_window = shooter[max(0, r - 20) : r + 1]
    stance = be._stance(shooter, r)
    h = np.nanmedian(stance[:, 3]) if np.isfinite(stance).any() else np.nanmedian(shooter[:r, 3])
    usual = np.nanmedian(shooter[:r, 3]) if np.isfinite(shooter[:r, 3]).any() else np.nan
    return {
        "q_ball_frames": float(np.isfinite(ball_window).all(axis=1).sum() / 8),
        "q_shooter_frames": float(np.isfinite(shooter_window).all(axis=1).sum() / 21),
        "q_unit_ratio": float(h / usual) if np.isfinite(usual) and usual > 0 else np.nan,
        "q_shooter_px": float(h),
    }


def add_splits(table: pd.DataFrame, shot_value: pd.Series) -> pd.DataFrame:
    """2-point and 3-point copies of release height and defender distance (blank otherwise)."""
    out = table.copy()
    for feature in ["release_height_bh", "defender_distance_bh"]:
        for value in (2, 3):
            out[f"{feature}_{value}pt"] = out[feature].where(shot_value.eq(value).to_numpy())
    return out


def shooter_key(clip: dict) -> str:
    """Key of the clip's single shooter; ValueError if there is not exactly one."""
    keys = [
        k
        for k, v in clip.items()
        if k != "ball"
        and isinstance(v, dict)
        and isinstance(v.get("event"), dict)
        and v["event"].get("actionType") in be.SHOT_ACTIONS
    ]
    if len(keys) != 1:
        raise ValueError(f"expected one shooter, found {keys}")
    return keys[0]


def build_table() -> pd.DataFrame:
    """Cohort box table plus quality and split features; checks the release frames reproduce."""
    path = WORK / "box_features_round3.parquet"
    if path.exists():
        return pd.read_parquet(path)
    table = pd.read_parquet(COHORT / "box_features.parquet")
    rows, mismatched = [], 0
    for game, part in table.groupby(table["clip"].str.split("/").str[1]):
        with gzip.open(LABELS / f"{game}_labels.json.gz", "rt") as source:
            clips = json.load(source)
        for row in part.itertuples():
            clip = clips[row.clip]
            key = shooter_key(clip)
            shooter, ball = be.steady(be.boxes(clip[key])), be.boxes(clip.get("ball") or {})
            r = be.release_frame(shooter, ball)
            mismatched += r != int(row.release_frame)
            rows.append(
                {"shot_id": row.shot_id, **quality_features(clip, key, int(row.release_frame))}
            )
    if mismatched:
        raise ValueError(f"{mismatched} release frames do not reproduce the cohort")
    shots = pd.read_parquet(COHORT / "shots.parquet")[["shot_id", "shot_value"]]
    table = table.merge(pd.DataFrame(rows), on="shot_id", validate="one_to_one")
    table = table.merge(shots, on="shot_id", how="left", validate="one_to_one")
    table = add_splits(table, table.pop("shot_value"))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


# ---------------------------------------------------------------- models


def allow(features: list[str]) -> None:
    """Let models.feature_columns accept this round's added box columns."""
    EXTRA_FEATURES["boxes"] = EXTRA_FEATURES["boxes"] | set(features)
    models.ALLOWED_FEATURES = models.ALLOWED_FEATURES | set(features)


def config_for(box: list[str] | None, params: dict, seed: int) -> dict:
    """The round's configuration with a seed, box-feature subset and XGBoost overrides."""
    return {
        **CONFIG,
        "seed": seed,
        "extra_features": box,
        "xgboost": {**CONFIG["xgboost"], **params},
    }


def fit_predict(fit: pd.DataFrame, held: pd.DataFrame, box, params, seed) -> np.ndarray:
    """Fit the base (``box`` None; ``params`` overrides XGBoost) or box model on ``fit`` rows and
    return probabilities for ``held``.
    """
    config = config_for(box, params, seed)
    name, extra = ("xgboost_boxes", "boxes") if box else ("xgboost", None)
    numeric, categorical = models.feature_columns(config, extra)
    features = numeric + categorical
    pipeline = models.make_pipeline(name, config, extra).fit(fit[features], fit["y_true"])
    return pipeline.predict_proba(held[features])[:, 1]


def select(pool: pd.DataFrame, box, folds: int) -> tuple[dict, list[dict]]:
    """The grid setting with the lowest pooled Brier over date-blocked folds of pool (seed 42)."""
    fold = models.date_folds(pool, folds)
    scores = []
    for params in GRID:
        p = np.empty(len(pool))
        for k in range(folds):
            held = fold.eq(k).to_numpy()
            p[held] = fit_predict(pool[~held], pool[held], box, params, 42)
        scores.append({**params, "brier": float(np.mean((p - pool["y_true"].to_numpy()) ** 2))})
    best = min(range(len(GRID)), key=lambda i: (scores[i]["brier"], i))
    return GRID[best], scores


def dev_pool(table: pd.DataFrame) -> pd.DataFrame:
    """Train+validation shots joined to the round's feature ``table`` and assigned to date-blocked
    folds. Raises ValueError unless the pool has the expected 7,726 shots.
    """
    shots = pd.read_parquet(COHORT / "shots.parquet")
    models.validate_splits(shots)
    shots = shots.merge(table, on="shot_id", how="left", validate="one_to_one")
    shots = models.select_shots(shots, CONFIG)
    pool = shots.loc[shots["split"].isin(["train", "validation"])].assign(split="cv")
    if pool["split"].ne("cv").any() or len(pool) != 7726:
        raise ValueError("unexpected development pool")
    pool["fold"] = models.date_folds(pool, OUTER)
    return pool


def cv_predictions(pool: pd.DataFrame, name: str, box, tuned: bool) -> pd.DataFrame:
    """Seed-by-seed out-of-fold predictions (nested selection when tuned), cached per design."""
    path = WORK / "cv" / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"game_id": str})
    chosen = {}
    for k in range(OUTER):
        if tuned:
            inner = pool.loc[pool["fold"].ne(k)]
            chosen[k], scores = select(inner, box, INNER)
            write_json(WORK / "cv" / f"{name}_fold{k}_grid.json", scores)
        else:
            chosen[k] = {}
        print(f"  {name} fold {k}: {chosen[k] or 'D0 settings'}", flush=True)
    frames = []
    for seed in SEEDS:
        for k in range(OUTER):
            fit, held = pool.loc[pool["fold"].ne(k)], pool.loc[pool["fold"].eq(k)]
            p = fit_predict(fit, held, box, chosen[k], seed)
            frames.append(held[ID].assign(model=name, seed=seed, p_make=p, status="ok"))
    out = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    write_json(WORK / "cv" / f"{name}_settings.json", {str(k): v for k, v in chosen.items()})
    return out


def seed_mean(frame: pd.DataFrame) -> pd.DataFrame:
    """Average ``p_make`` over seeds for each shot and model."""
    keys = ["shot_id", "game_id", "cohort", "split", "y_true", "model", "status"]
    return frame.groupby(keys, as_index=False)["p_make"].mean()


def compare(candidate: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    """Paired game bootstrap; negative = candidate better."""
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
        merged = a.merge(b, on="shot_id", suffixes=("_old", "_new"))
        y = merged["y_true_old"]
        gains.append(
            float(((merged.p_make_old - y) ** 2).mean() - ((merged.p_make_new - y) ** 2).mean())
        )
    return gains


def dev() -> None:
    """Development stage: cross-validate every design on train+validation only, apply the round's
    keep rules and write the comparison table and frozen design to ``REPORT``.
    """
    table = build_table()
    allow(QUALITY + SPLITS)
    pool = dev_pool(table)
    print(f"development pool: {len(pool)} shots, {pool.game_id.nunique()} games", flush=True)
    print(table[QUALITY + SPLITS].describe(percentiles=[0.01, 0.5, 0.99]).round(3).to_string())

    runs = {
        "plain_d0": cv_predictions(pool, "plain_d0", None, False),
        "boxes9_d0": cv_predictions(pool, "boxes9_d0", BOXES_NINE, False),
        "P0": cv_predictions(pool, "P0", BOXES_SEVEN, False),
    }
    # The CV loop must reproduce the existing D0 cross-validation exactly for seed 42.
    old = pd.read_csv("artifacts/h1_rebuild_cv_d0/cv_predictions.csv", dtype={"game_id": str})
    for mine, theirs in [("plain_d0", "xgboost"), ("boxes9_d0", "xgboost_boxes")]:
        a = runs[mine].loc[runs[mine].seed.eq(42)].set_index("shot_id").p_make.sort_index()
        b = old.loc[old.model.eq(theirs)].set_index("shot_id").p_make.sort_index()
        diff = float((a - b.loc[a.index]).abs().max())
        print(f"reproduces D0 {theirs}: max |difference| {diff:.2e}", flush=True)
        if diff > 1e-6:
            raise ValueError("the round's CV loop does not reproduce D0")

    rows = []

    def record(step, box_name, plain_name, last=None, kept=None, note=""):
        box, plain = runs[box_name], runs[plain_name]
        h1 = compare(seed_mean(box), seed_mean(plain))
        row = {
            "step": step,
            "box_model": box_name,
            "plain_model": plain_name,
            "note": note,
            "shots": h1["shots"],
            "games": h1["games"],
            "h1_delta": h1["delta"],
            "h1_lo": h1["lo"],
            "h1_hi": h1["hi"],
            "h1_per_seed": [
                compare(box[box.seed.eq(s)], plain[plain.seed.eq(s)])["delta"] for s in SEEDS
            ],
        }
        if last:
            g = compare(seed_mean(box), seed_mean(runs[last]))
            seeds = per_seed_gains(box, runs[last])
            ok = -g["delta"] > g["se"] and sum(x > 0 for x in seeds) >= 5
            row.update(
                vs=last,
                gain=-g["delta"],
                gain_lo=-g["hi"],
                gain_hi=-g["lo"],
                one_se=g["se"],
                seeds_positive=sum(x > 0 for x in seeds),
                gain_per_seed=seeds,
                kept=ok,
            )
        rows.append(row)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        return row.get("kept")

    record("D0 nine boxes (reference)", "boxes9_d0", "plain_d0")
    record("P0 seven pre-release boxes", "P0", "plain_d0")

    runs["plain_tuned"] = cv_predictions(pool, "plain_tuned", None, True)
    runs["T"] = cv_predictions(pool, "T", BOXES_SEVEN, True)
    tuned = record("T = P0, both models tuned", "T", "plain_tuned", last="P0")
    plain = "plain_tuned" if tuned else "plain_d0"
    kept, kept_box = ("T", BOXES_SEVEN) if tuned else ("P0", BOXES_SEVEN)

    for step, added in [("Q", QUALITY), ("I", SPLITS)]:
        box = kept_box + added
        runs[step] = cv_predictions(pool, step, box, tuned)
        ok = record(f"{step} = {kept} + {', '.join(added)}", step, plain, last=kept)
        if ok:
            kept, kept_box = step, box

    REPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORT / "summary.csv", index=False)
    settings = {
        n: json.loads((WORK / "cv" / f"{n}_settings.json").read_text())
        for n in ["plain_tuned", "T", "Q", "I"]
        if (WORK / "cv" / f"{n}_settings.json").exists()
    }
    write_json(
        REPORT / "dev_summary.json",
        {
            "protocol": "docs/h1_round3.md",
            "seeds": SEEDS,
            "grid": GRID,
            "rows": rows,
            "selected_settings_by_outer_fold": settings,
            "frozen_design": {"name": kept, "box_features": kept_box, "tuned": tuned},
            "quality_and_split_feature_summary": table[QUALITY + SPLITS].describe().to_dict(),
        },
    )
    print("frozen design:", kept, kept_box, "tuned" if tuned else "D0 settings")


# ---------------------------------------------------------------- the single test scoring


def final() -> None:
    """Test stage, run once: score the frozen design on the test split over all seeds and write
    predictions and the summary to ``REPORT/test``. Refuses a non-empty output folder.
    """
    out = REPORT / "test"
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; the test split is scored once")
    frozen = json.loads((REPORT / "dev_summary.json").read_text())["frozen_design"]
    table = build_table()
    allow(QUALITY + SPLITS)
    shots = pd.read_parquet(COHORT / "shots.parquet")
    models.validate_splits(shots)
    shots = models.select_shots(
        shots.merge(table, on="shot_id", how="left", validate="one_to_one"), CONFIG
    )
    dev_rows = shots.loc[shots["split"].isin(["train", "validation"])]
    train, test = shots.loc[shots["split"].eq("train")], shots.loc[shots["split"].eq("test")]
    box = frozen["box_features"]
    # Primary: the frozen design and plain XGBoost with the same settings. Secondary (added
    # before scoring, docs/h1_round3.md): plain XGBoost tuned by the 5-fold search, and P0.
    lineup = [("plain", None), ("boxes", box), ("plain_tuned", None), ("p0", BOXES_SEVEN)]
    settings = {}
    for name, features in lineup:
        if frozen["tuned"] or name == "plain_tuned":
            settings[name], scores = select(dev_rows, features, OUTER)
            write_json(out / f"{name}_grid.json", scores)
        else:
            settings[name] = {}
    frames = []
    for seed in SEEDS:
        for name, features in lineup:
            tick = time.perf_counter()
            p = fit_predict(train, test, features, settings[name], seed)
            frames.append(test[ID].assign(model=name, seed=seed, p_make=p, status="ok"))
            print(f"seed {seed} {name}: {time.perf_counter() - tick:.1f}s", flush=True)
    preds = pd.concat(frames, ignore_index=True)
    preds.to_csv(out / "test_predictions_by_seed.csv", index=False)
    mean = seed_mean(preds)
    mean.to_csv(out / "test_predictions_seed_mean.csv", index=False)
    plain, boxes = mean.loc[mean.model.eq("plain")], mean.loc[mean.model.eq("boxes")]
    result = {
        "protocol": "docs/h1_round3.md",
        "design": frozen,
        "settings": settings,
        "seeds": SEEDS,
        "fit_on": "training games only",
        "shots": len(boxes),
        "games": int(boxes.game_id.nunique()),
        "brier": {m: float(((g.p_make - g.y_true) ** 2).mean()) for m, g in mean.groupby("model")},
        "boxes_minus_plain": compare(boxes, plain),
        "secondary": {
            "boxes_minus_plain_tuned": compare(boxes, mean.loc[mean.model.eq("plain_tuned")]),
            "p0_minus_plain": compare(mean.loc[mean.model.eq("p0")], plain),
            "boxes_minus_p0": compare(boxes, mean.loc[mean.model.eq("p0")]),
        },
        "per_seed": {
            str(s): compare(
                preds[preds.model.eq("boxes") & preds.seed.eq(s)],
                preds[preds.model.eq("plain") & preds.seed.eq(s)],
            )["delta"]
            for s in SEEDS
        },
        "frozen_h1_reference": {"delta": -0.00067, "lo": -0.00237, "hi": 0.00096},
    }
    write_json(out / "summary.json", result)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    {"dev": dev, "final": final}[sys.argv[1]]()
