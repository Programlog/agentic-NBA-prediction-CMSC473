"""Clip-position audit of the frozen H1 box features, as fixed in docs/h1_clip_position_audit.md.

    python -m scripts.h1_clip_position_audit

No new test scoring: the frozen test predictions are only re-compared on a subset.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_shots import basketevent as be
from nba_shots.common import BOX_FEATURES, write_json
from scripts import h1_round4 as r4

WORK = Path("artifacts/h1_clip_position")
REPORT = Path("reports/basketevent_h1_clip_position")
NINE = sorted(BOX_FEATURES)
START, END = 75, 5  # release at least 75 frames in, at least 5 frames before the clip ends
FROZEN_TEST = Path("reports/basketevent_h1_test/test_predictions_seed_mean.csv")


def clip_lengths(shots: pd.DataFrame, open_labels) -> pd.Series:
    """Usable frames per shot clip (min of shooter and ball track lengths)."""
    out = {}
    for game, part in shots.groupby("game_id"):
        clips = open_labels(game)
        for row in part.itertuples():
            clip = clips[row.clip]
            key = r4.shooter_keys(clip)[0]
            out[row.shot_id] = min(len(be.boxes(clip[key])), len(be.boxes(clip.get("ball") or {})))
    return pd.Series(out, name="clip_frames")


def lengths(shots: pd.DataFrame, name: str, open_labels) -> pd.Series:
    """Clip length in frames for every shot, cached in ``WORK/<name>_lengths.parquet``."""
    path = WORK / f"{name}_lengths.parquet"
    if path.exists():
        return pd.read_parquet(path)["clip_frames"]
    s = clip_lengths(shots, open_labels)
    WORK.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(path)
    return s


def bucket(r: pd.Series) -> pd.Series:
    """Bucket release frames into ``r<20``, ``20-(START-1)`` and ``>=START``."""
    return pd.cut(r, [-1, 19, START - 1, np.inf], labels=["r<20", f"20-{START - 1}", f">={START}"])


def main() -> None:
    """Run the audit: measure how close each release is to the clip's start and end, compare the box
    model's gain on "safe" shots with all shots (development CV and the frozen test predictions),
    and write the comparison table and verdict to ``REPORT``.
    """
    REPORT.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(r4.COHORT / "box_features.parquet")

    # ---- development: exposure
    shots = r4.dev_shots()
    dev = r4.models.select_shots(
        shots.merge(feats[["shot_id", "clip", "release_frame", *NINE]], on="shot_id"), r4.CONFIG
    )
    n = lengths(dev, "dev", r4.DevLabels(set(shots["game_id"])))
    dev = dev.merge(n, left_on="shot_id", right_index=True, validate="one_to_one")
    dev["after"] = dev["clip_frames"] - 1 - dev["release_frame"]
    dev["safe"] = dev["release_frame"].ge(START) & dev["after"].ge(END)
    exposure = {
        "make_rate_by_release_position": dev.groupby(bucket(dev["release_frame"]), observed=True)
        .y_true.agg(["size", "mean"])
        .reset_index()
        .astype({"release_frame": str})
        .to_dict(orient="records"),
        "make_rate_by_frames_after": dev.groupby(dev["after"].ge(END))
        .y_true.agg(["size", "mean"])
        .reset_index()
        .to_dict(orient="records"),
        "missing_rate_by_outcome": {
            f: dev.groupby("y_true")[f].apply(lambda s: float(s.isna().mean())).to_dict()
            for f in NINE
        },
        "safe_shots": int(dev["safe"].sum()),
        "safe_make_rate": float(dev.loc[dev["safe"], "y_true"].mean()),
        "unsafe_make_rate": float(dev.loc[~dev["safe"], "y_true"].mean()),
    }
    print(json.dumps(exposure, indent=1, default=str), flush=True)

    # ---- development: forward-only CV, all vs clip-safe
    r4.WORK = WORK
    cohort4 = pd.read_parquet(Path("artifacts/h1_round4/cohort.parquet"))
    pool = r4.dev_pool(cohort4).merge(
        dev[["shot_id", "safe", *NINE]], on="shot_id", validate="one_to_one"
    )
    safe = pool.loc[pool["safe"]]
    designs = [("B", None), ("C9", NINE), ("C7", r4.SEVEN)]
    runs = {}
    for tag, frame in [("all", pool), ("safe", safe)]:
        for name, box in designs:
            runs[f"{name}_{tag}"] = r4.cv_predictions(frame, f"{name}_{tag}", box, True)
    rows = []
    for cand in ("C9", "C7"):
        for tag in ("all", "safe"):
            a, b = runs[f"{cand}_{tag}"], runs[f"B_{tag}"]
            c = r4.compare(r4.seed_mean(a), r4.seed_mean(b))
            seeds = r4.per_seed_gains(a, b)
            rows.append(
                {
                    "where": "development forward-only",
                    "comparison": f"{cand} - B",
                    "subset": tag,
                    **c,
                    "seeds_better": sum(g > 0 for g in seeds),
                }
            )

    # ---- frozen test predictions, re-compared on the clip-safe subset (no refit)
    test_shots = pd.read_parquet(r4.COHORT / "shots.parquet", filters=[("split", "==", "test")])
    test = r4.models.select_shots(
        test_shots.merge(feats[["shot_id", "clip", "release_frame"]], on="shot_id"), r4.CONFIG
    )

    def open_any(game: str) -> dict:
        with gzip.open(r4.LABELS / f"{game}_labels.json.gz", "rt") as stream:
            return json.load(stream)

    tn = lengths(test, "test", open_any)
    test = test.merge(tn, left_on="shot_id", right_index=True, validate="one_to_one")
    test["safe"] = test["release_frame"].ge(START) & (
        test["clip_frames"] - 1 - test["release_frame"]
    ).ge(END)
    frozen = pd.read_csv(FROZEN_TEST, dtype={"game_id": str})
    plain, boxes = (
        frozen.loc[frozen.model.eq("xgboost")],
        frozen.loc[frozen.model.eq("xgboost_boxes")],
    )
    if set(plain.shot_id) != set(test.shot_id):
        raise ValueError("frozen test predictions do not cover the test cohort")
    for tag, ids in [("all", set(test.shot_id)), ("safe", set(test.loc[test.safe, "shot_id"]))]:
        c = r4.compare(boxes[boxes.shot_id.isin(ids)], plain[plain.shot_id.isin(ids)])
        rows.append(
            {"where": "frozen H1 test (no refit)", "comparison": "C9 - B", "subset": tag, **c}
        )
    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "comparisons.csv", index=False)
    print(table.round(5).to_string(), flush=True)

    def ratio(where, comp):
        t = table.loc[table["where"].eq(where) & table["comparison"].eq(comp)].set_index("subset")
        return float(t.loc["safe", "delta"] / t.loc["all", "delta"])

    ratios = {
        "dev C9": ratio("development forward-only", "C9 - B"),
        "dev C7": ratio("development forward-only", "C7 - B"),
        "test C9": ratio("frozen H1 test (no refit)", "C9 - B"),
    }
    verdict = (
        "not explained by clip position"
        if all(r >= 0.5 for r in ratios.values())
        else "possibly driven by clip position"
    )
    write_json(
        REPORT / "summary.json",
        r4.clean(
            {
                "protocol": "docs/h1_clip_position_audit.md",
                "exposure": exposure,
                "test_safe_shots": int(test["safe"].sum()),
                "test_shots": len(test),
                "test_make_rate_safe": float(test.loc[test.safe, "y_true"].mean()),
                "test_make_rate_unsafe": float(test.loc[~test.safe, "y_true"].mean()),
                "comparisons": rows,
                "restricted_over_unrestricted": ratios,
                "verdict": verdict,
            }
        ),
    )
    print(ratios, verdict)


if __name__ == "__main__":
    main()
