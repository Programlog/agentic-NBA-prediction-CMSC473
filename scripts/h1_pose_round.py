"""H1 pose round, as written in docs/h1_pose_round.md.

    python scripts/h1_pose_round.py extract [--limit N]   # YOLO pose keypoints; reads no outcomes
    python scripts/h1_pose_round.py cv                    # features, cross-validation, comparisons

Keypoints go to artifacts/h1_pose_round/pose.jsonl (resumable); summaries to
reports/basketevent_h1_pose_round/. Never reads the test split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nba_shots import models
from nba_shots.common import write_json
from scripts import h1_measurement_check as check
from scripts import h1_round3 as r3

COHORT = r3.COHORT
COLLECTION = Path("data/basketevent_rebuild/collection")
WORK = Path("artifacts/h1_pose_round")
REPORT = Path("reports/basketevent_h1_pose_round")
MIN_CONF, MIN_IOU = 0.5, 0.5
SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE = (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)
POSE = [
    "pose_elbow_angle",
    "pose_wrist_above_shoulder",
    "pose_elbow_above_shoulder",
    "pose_release_height",
    "pose_knee_angle",
]
FOLDS = 5


# ---------------------------------------------------------------- extraction (no outcomes)


def _pose_with_keypoints(pose_model, frame, shooter_box, ball_box) -> dict:
    """The measurement check's pose step, plus the matched person's 17 keypoints."""
    result = pose_model.predict(frame[..., ::-1], verbose=False, device="cpu")[0]
    sx1, sy1, sw, sh = shooter_box
    target = (sx1, sy1, sx1 + sw, sy1 + sh)
    best, best_iou = None, 0.0
    if result.keypoints is not None and len(result.boxes):
        for i, box in enumerate(result.boxes.xyxy.numpy()):
            overlap = check.iou(box, target)
            if overlap > best_iou:
                best, best_iou = i, overlap
    out = {"pose_iou": best_iou}
    if best is None or best_iou < MIN_IOU:
        return {**out, "pose_status": "no_matching_person"}
    keypoints = result.keypoints.data.numpy()[best]
    return {**out, "pose_status": "ok", "keypoints": keypoints.round(2).tolist()}


def video_shots() -> pd.DataFrame:
    """The D0 unblocked jump shots with video (development games only)."""
    shots = pd.read_parquet(COHORT / "shots.parquet")
    table = pd.read_parquet(COHORT / "box_features.parquet")
    shots = models.select_shots(
        shots.merge(table[["shot_id", "has_video"]], on="shot_id"), r3.CONFIG
    )
    video = shots.loc[shots.has_video]
    if video.split.ne("train").any():
        raise ValueError("video shots outside the training split")
    return video


def extract(limit: int | None) -> None:
    """Run YOLO pose on every video shot (optionally the first ``limit``), keeping keypoints."""
    WORK.mkdir(parents=True, exist_ok=True)
    sample = WORK / "sample.txt"
    sample.write_text("\n".join(sorted(video_shots().shot_id)) + "\n")
    check._pose = _pose_with_keypoints
    check.measure(COHORT, COLLECTION, WORK, "pose", limit, None, sample)


# ---------------------------------------------------------------- features


def _point(kp: np.ndarray, i: int):
    return kp[i, :2] if kp[i, 2] >= MIN_CONF else None


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def pose_features(keypoints) -> dict:
    """The five pose features from one person's 17 COCO keypoints (x, y, confidence)."""
    values = {name: np.nan for name in POSE}
    if keypoints is None:
        return values
    kp = np.asarray(keypoints, dtype=float)
    shoulders = [p for p in (_point(kp, i) for i in SHOULDER) if p is not None]
    hips = [p for p in (_point(kp, i) for i in HIP) if p is not None]
    torso = (
        float(np.linalg.norm(np.mean(shoulders, axis=0) - np.mean(hips, axis=0)))
        if shoulders and hips
        else np.nan
    )
    if not torso >= 1:
        torso = np.nan
    # Shooting arm: the side whose wrist is higher on screen (smaller y).
    sides = [s for s in (0, 1) if _point(kp, WRIST[s]) is not None]
    if sides:
        s = min(sides, key=lambda k: kp[WRIST[k], 1])
        shoulder, elbow, wrist = _point(kp, SHOULDER[s]), _point(kp, ELBOW[s]), kp[WRIST[s], :2]
        if shoulder is not None and elbow is not None:
            values["pose_elbow_angle"] = _angle(shoulder, elbow, wrist)
        if shoulder is not None:
            values["pose_wrist_above_shoulder"] = (shoulder[1] - wrist[1]) / torso
            if elbow is not None:
                values["pose_elbow_above_shoulder"] = (shoulder[1] - elbow[1]) / torso
        ankles = [p for p in (_point(kp, i) for i in ANKLE) if p is not None]
        if ankles:
            values["pose_release_height"] = (np.mean(ankles, axis=0)[1] - wrist[1]) / torso
    knees = []
    for side in (0, 1):
        hip, knee, ankle = (_point(kp, j[side]) for j in (HIP, KNEE, ANKLE))
        if hip is not None and knee is not None and ankle is not None:
            knees.append(_angle(hip, knee, ankle))
    if knees:
        values["pose_knee_angle"] = float(np.mean(knees))
    return {k: float(v) for k, v in values.items()}


def pose_table(video: pd.DataFrame) -> pd.DataFrame:
    """One row per video shot with its pose status and pose features; unmeasured shots stay NaN with
    an explicit status.
    """
    rows = [json.loads(line) for line in (WORK / "pose.jsonl").read_text().splitlines() if line]
    log = pd.DataFrame(rows).drop_duplicates("shot_id", keep="last")
    log = video[["shot_id"]].merge(log, on="shot_id", how="left", validate="one_to_one")
    log["pose_status"] = log["pose_status"].where(log["status"].eq("ok"), log["status"])
    log["pose_status"] = log["pose_status"].fillna("not_measured")
    feats = [
        pose_features(k if isinstance(k, list) else None)
        for k in log.get("keypoints", [None] * len(log))
    ]
    return pd.concat([log[["shot_id", "pose_status"]], pd.DataFrame(feats)], axis=1)


# ---------------------------------------------------------------- cross-validation


def cv() -> None:
    """Cross-validate models with and without the pose features over all seeds and write the pose
    features, seed-averaged predictions and summary to ``REPORT``.
    """
    video = video_shots()
    pose = pose_table(video)
    coverage = pose.pose_status.value_counts().to_dict()
    measured = pose[POSE].notna().mean().to_dict()
    status = pose.merge(video[["shot_id", "y_true"]], on="shot_id")
    make_by_status = status.groupby("pose_status").y_true.agg(["size", "mean"]).to_dict("index")
    print("pose status:", coverage, "\nshare measured:", measured, "\nmake rate:", make_by_status)
    print(pose[POSE].describe(percentiles=[0.05, 0.5, 0.95]).round(2).to_string(), flush=True)

    table = r3.build_table().merge(pose.drop(columns="pose_status"), on="shot_id", how="left")
    r3.allow(r3.QUALITY + r3.SPLITS + POSE)
    shots = pd.read_parquet(COHORT / "shots.parquet")
    models.validate_splits(shots)
    shots = models.select_shots(
        shots.merge(table, on="shot_id", how="left", validate="one_to_one"), r3.CONFIG
    )
    pool = shots.loc[shots["split"].isin(["train", "validation"])].assign(split="cv")
    is_video = pool.has_video.to_numpy()
    if is_video.sum() != len(video) or pool.loc[~is_video, POSE].notna().any().any():
        raise ValueError("pose features must exist only for the video shots")
    fold = pd.Series(-1, index=pool.index)
    fold[is_video] = models.date_folds(pool.loc[is_video], FOLDS)

    designs = {
        "A": None,
        "B": r3.BOXES_SEVEN,
        "C": POSE,
        "D": r3.BOXES_SEVEN + POSE,
    }
    path = WORK / "cv_predictions.csv"
    if path.exists():
        preds = pd.read_csv(path, dtype={"game_id": str})
    else:
        frames = []
        for seed in r3.SEEDS:
            for k in range(FOLDS):
                held = fold.eq(k).to_numpy()
                fit, test = pool.loc[~held], pool.loc[held]
                for name, box in designs.items():
                    p = r3.fit_predict(fit, test, box, {}, seed)
                    frames.append(test[r3.ID].assign(model=name, seed=seed, p_make=p, status="ok"))
            print(f"seed {seed} done", flush=True)
        preds = pd.concat(frames, ignore_index=True)
        preds.to_csv(path, index=False)
    mean = r3.seed_mean(preds)

    def comp(a, b):
        both = pd.concat(
            [
                mean[mean.model.eq(b)].assign(model="base"),
                mean[mean.model.eq(a)].assign(model="cand"),
            ]
        )
        c = r3.compare(mean[mean.model.eq(a)], mean[mean.model.eq(b)])
        wide = models_paired(both)
        per_seed = [
            r3.compare(
                preds[preds.model.eq(a) & preds.seed.eq(s)],
                preds[preds.model.eq(b) & preds.seed.eq(s)],
            )["delta"]
            for s in r3.SEEDS
        ]
        return {**c, "bonferroni_97_5": wide, "per_seed": per_seed}

    result = {
        "protocol": "docs/h1_pose_round.md",
        "shots": len(video),
        "games": int(video.game_id.nunique()),
        "make_rate": float(video.y_true.mean()),
        "pose_status": coverage,
        "share_measured": measured,
        "make_rate_by_pose_status": make_by_status,
        "pose_feature_summary": pose[POSE].describe().to_dict(),
        "brier": {m: float(((g.p_make - g.y_true) ** 2).mean()) for m, g in mean.groupby("model")},
        "primary": {"C_minus_A": comp("C", "A"), "D_minus_B": comp("D", "B")},
        "context": {"B_minus_A": comp("B", "A"), "D_minus_A": comp("D", "A")},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(
        REPORT / "summary.json",
        json.loads(json.dumps(result, default=float).replace("NaN", "null")),
    )
    pose.to_csv(REPORT / "pose_features.csv", index=False)
    mean.to_csv(REPORT / "cv_predictions_seed_mean.csv", index=False)
    print(
        json.dumps({k: result[k] for k in ["brier", "primary", "context"]}, indent=2, default=float)
    )


def models_paired(both: pd.DataFrame) -> list[float]:
    """97.5% game-bootstrap interval, resampled as in evaluation.paired_comparison."""
    wide = both.pivot_table(
        index=["shot_id", "game_id", "y_true"], columns="model", values="p_make"
    )
    wide = wide.reset_index()
    d = (wide.cand - wide.y_true) ** 2 - (wide.base - wide.y_true) ** 2
    groups = d.groupby(wide.game_id)
    sums, sizes = groups.sum().to_numpy(), groups.size().to_numpy()
    indices = np.random.default_rng(42).integers(0, len(sums), size=(1000, len(sums)))
    samples = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return [float(v) for v in np.quantile(samples, [0.0125, 0.9875])]


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--limit" else None)
    else:
        cv()
