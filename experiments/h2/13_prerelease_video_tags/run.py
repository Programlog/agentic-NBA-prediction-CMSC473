"""Prepare, review, tag and score the frozen Experiment 13 cohort."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import frames
import joblib
import numpy as np
import pandas as pd
import requests
import scoring
import tagging
from cohort import COHORT, ROOT, selection, sha256

WORK = Path("artifacts/h2_13")
API_CACHE = WORK / "api_cache"
ARMS = ("multi", "single")
LOCK = ROOT / "final_lock.json"


def write_json(path, data, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("x") as stream:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def frozen_selection():
    selected = selection()
    if selected.to_csv(index=False) != (ROOT / "selection.csv").read_text():
        raise ValueError("Frozen selection differs")
    return selected


def load_shots(splits):
    return pd.read_parquet(COHORT / "shots.parquet", filters=[("split", "in", list(splits))])


def frame_paths(work, split):
    return work / f"reviews_{split}.json", work / f"tags_{split}.json"


def freeze_values(work):
    inputs = [
        ROOT / name
        for name in (
            "protocol.md",
            "selection.csv",
            "cohort.py",
            "frames.py",
            "tagging.py",
            "scoring.py",
            "run.py",
        )
    ] + [
        work / "fitted.joblib",
        work / "pilot.json",
        work / "predictions_validation.csv",
        *frame_paths(work, "train"),
        *frame_paths(work, "validation"),
    ]
    return {path.name: sha256(path) for path in inputs}


def ensure_final(work):
    if not LOCK.exists() or json.loads(LOCK.read_text()) != freeze_values(work):
        raise ValueError("Reserved games require a valid final lock")
    if not json.loads((work / "pilot.json").read_text())["gate_passed"]:
        raise ValueError("Pilot gate did not pass")
    committed = subprocess.check_output(
        ["git", "show", f"HEAD:{LOCK.relative_to(Path.cwd())}"], text=True
    )
    if committed != LOCK.read_text():
        raise ValueError("Commit the final lock before opening reserved games")


def prepare(work, rows, split, download):
    manifest_path = work / f"review_manifest_{split}.csv"
    game_context = load_shots([split])[["shot_id", "period", "game_clock_seconds"]]
    manifest = rows[["shot_id"]].merge(game_context, on="shot_id", validate="one_to_one")
    manifest["clip"] = manifest.shot_id.map(lambda shot: str(frames.local_clip(work, shot)))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    if not download:
        return

    def fetch(row):
        try:
            frames.acquire(row.video, frames.local_clip(work, row.shot_id))
            return row.shot_id, "downloaded"
        except (requests.RequestException, OSError) as error:
            return row.shot_id, type(error).__name__

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = {}
        for shot_id, status in pool.map(fetch, rows.itertuples(index=False)):
            results[shot_id] = status
            if len(results) % 20 == 0:
                print(f"{split}: {len(results)}/{len(rows)} downloads attempted", flush=True)
    write_json(work / f"downloads_{split}.json", results)
    print(pd.Series(results).value_counts().to_string())


def record_review(work, split, args):
    review_path, _ = frame_paths(work, split)
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    if args.shot in reviews:
        raise ValueError("Shot already reviewed")
    if args.release is None:
        reviews[args.shot] = {"status": "unusable", "reason": args.reason}
    else:
        if args.crop is None or (not args.overlay and not args.no_overlay):
            raise ValueError("Record the crop and masked overlays, or attest to their absence")
        clip = frames.local_clip(work, args.shot)
        review = {
            "status": "verified",
            "release_frame": args.release,
            "clip_sha256": sha256(clip),
            "crop": args.crop,
            "overlay_boxes": args.overlay,
        }
        frames.inference_sheet(clip, review)
        reviews[args.shot] = review
    write_json(review_path, reviews)


def tag_split(work, rows, split, reviewed_only=False):
    review_path, tags_path = frame_paths(work, split)
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    missing = set(rows.shot_id) - reviews.keys()
    if missing and not reviewed_only:
        raise ValueError(f"{split}: {len(missing)} release reviews are still pending")
    ready = rows[rows.shot_id.isin(reviews)]
    if ready.empty:
        print(f"{split}: no reviewed shots available")
        return
    from openai import OpenAI

    for line in Path(".env").read_text().splitlines() if Path(".env").exists() else []:
        if line.startswith("OPENAI_API_KEY="):
            os.environ.setdefault("OPENAI_API_KEY", line.split("=", 1)[1].strip().strip("'\x22"))
    client = tagging.VisionClient(API_CACHE, OpenAI(max_retries=0, timeout=45))
    records = json.loads(tags_path.read_text()) if tags_path.exists() else {}
    for shot in ready.shot_id:
        if shot in records:
            continue
        review = reviews[shot]
        if review["status"] != "verified":
            records[shot] = {"status": "unusable", "reason": review["reason"]}
        else:
            try:
                sheet, indices = frames.inference_sheet(frames.local_clip(work, shot), review)
            except (OSError, ValueError, cv2.error):
                records[shot] = {"status": "frame_error"}
            else:
                records[shot] = {
                    **tagging.conditions(
                        lambda role, fields, prior=None: client.call(sheet, role, fields, prior)
                    ),
                    "status": "tagged",
                    "sheet_sha256": hashlib.sha256(sheet).hexdigest(),
                    "frame_indices": indices,
                    "clip_sha256": review["clip_sha256"],
                }
        write_json(tags_path, records)
    print(
        json.dumps(
            {
                "split": split,
                "reviewed": len(ready),
                "processed": len(records),
                "reviews_pending": len(missing),
                "api": client.status(),
            }
        )
    )


def read_tags(work, selected, split, exploratory=False):
    review_path, tags_path = frame_paths(work, split)
    records = json.loads(tags_path.read_text())
    reviews = json.loads(review_path.read_text())
    return validate_tag_records(records, reviews, selected, split, exploratory)


def validate_tag_records(records, reviews, selected, split, exploratory=False):
    expected = set(selected.shot_id)
    if set(records) != set(reviews) or not set(reviews) <= expected:
        raise ValueError(f"Inconsistent {split} review or tag records")
    if not exploratory and set(reviews) != expected:
        raise ValueError(f"Incomplete {split} review or tag records")
    for shot, record in records.items():
        review = reviews[shot]
        if record["status"] == "tagged":
            if (
                review["status"] != "verified"
                or record["clip_sha256"] != review["clip_sha256"]
                or max(record["frame_indices"]) != review["release_frame"]
            ):
                raise ValueError("Tags do not match the frozen release review")
            for arm in ARMS:
                tagging.validate(record[arm], tuple(tagging.SCHEMA))
        elif record["status"] == "frame_error" and review["status"] == "verified":
            continue
        elif record != review or record["status"] != "unusable":
            raise ValueError("Tag fallback does not match the release review")
    return records | {shot: {"status": "review_pending"} for shot in expected - reviews.keys()}


def coverage(records):
    def usable(record, arm):
        tags = record.get(arm, {})
        return all(
            any(tags.get(key, "unknown") != "unknown" for key in role)
            for role in (tagging.SETUP, tagging.CONTEST)
        )

    return {
        arm: sum(usable(record, arm) for record in records.values()) / len(records) for arm in ARMS
    }


def score(work, selected, split, exploratory=False):
    rows = selected[selected.split.eq(split)]
    tags = read_tags(work, rows, split, exploratory=exploratory)
    model_path = work / ("exploratory_fitted.joblib" if exploratory else "fitted.joblib")
    result_name = "pilot.json" if split == "validation" else "final.json"
    output = work / ("exploratory.json" if exploratory else result_name)
    if output.exists():
        raise ValueError(f"{split} has already been scored")
    shots = load_shots(["train", split])
    if split == "validation":
        train = selected.query("split == 'train'")
        train_tags = read_tags(work, train, "train", exploratory=exploratory)
        models = scoring.fit(shots, train, train_tags)
        joblib.dump(models, model_path)
    else:
        models = joblib.load(model_path)
    predictions, metrics, comparisons = scoring.evaluate(shots, rows, tags, models)
    for metric in metrics:
        group = predictions[predictions.model.eq(metric["model"])]
        metric["mean_p_make"] = float(group.p_make.mean())
        metric["make_rate"] = float(group.y_true.mean())
        bins = np.minimum((group.p_make * 10).astype(int), 9)
        calibration = group.groupby(bins).agg(
            predicted=("p_make", "mean"), actual=("y_true", "mean"), n=("y_true", "size")
        )
        metric["ece"] = float(
            ((calibration.predicted - calibration.actual).abs() * calibration.n).sum() / len(group)
        )
    used = coverage(tags)
    result = {
        "metrics": metrics,
        "comparisons": comparisons,
        "coverage": used,
        "shot_statuses": pd.Series([record["status"] for record in tags.values()])
        .value_counts()
        .to_dict(),
        "api": tagging.VisionClient(API_CACHE, None).status(),
    }
    if exploratory:
        result["exploratory"] = True
        result["gate_passed"] = False
        result["training_shot_statuses"] = (
            pd.Series([record["status"] for record in train_tags.values()]).value_counts().to_dict()
        )
        verified = [
            shot for shot, record in tags.items() if record["status"] in {"tagged", "frame_error"}
        ]
        if verified:
            clipped = predictions[predictions.shot_id.isin(verified)]
            paired = []
            if clipped.game_id.nunique() >= 2:
                paired = [
                    scoring.paired_comparison(
                        clipped, baseline, "multi", repetitions=10_000, seed=42
                    )
                    for baseline in (*scoring.BASELINES, "single")
                ]
            result["verified_validation"] = {
                "coverage": coverage({shot: tags[shot] for shot in verified}),
                "metrics": scoring.score_predictions(clipped),
                "comparisons": paired,
            }
    elif split == "validation":
        result["gate_passed"] = scoring.pilot_gate(metrics, used)
    else:
        wins = [row["brier_delta_95pct_interval"][1] < 0 for row in comparisons]
        result.update(beats_xgboost=all(wins[:2]), beats_matched_single=all(wins))
    prediction_name = "predictions_exploratory.csv" if exploratory else f"predictions_{split}.csv"
    predictions.to_csv(work / prediction_name, index=False)
    write_json(output, result, exclusive=True)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "review-sheet", "record-review", "tag", "score", "freeze-final"):
        sub = commands.add_parser(command)
        if command != "freeze-final":
            sub.add_argument("--split", choices=("train", "validation", "test"), required=True)
        if command == "tag":
            sub.add_argument("--reviewed-only", action="store_true")
        if command == "score":
            sub.add_argument("--exploratory", action="store_true")
        if command == "prepare":
            sub.add_argument("--download", action="store_true")
        if command in ("review-sheet", "record-review"):
            sub.add_argument("--shot", required=True)
        if command == "review-sheet":
            sub.add_argument("--start", required=True, type=int)
            sub.add_argument("--stop", required=True, type=int)
            sub.add_argument("--step", default=1, type=int)
            sub.add_argument("--output", required=True, type=Path)
        if command == "record-review":
            mode = sub.add_mutually_exclusive_group(required=True)
            mode.add_argument("--release", type=int)
            mode.add_argument(
                "--reason", choices=("missing_clip", "uncertain_release", "unusable_crop")
            )
            sub.add_argument("--crop", type=int, nargs=4)
            sub.add_argument("--overlay", action="append", type=int, nargs=4, default=[])
            sub.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args()
    if args.command == "score" and args.exploratory and args.split != "validation":
        parser.error("Exploratory scoring requires validation")
    work = args.work
    selected = frozen_selection()
    if args.command == "freeze-final":
        if not json.loads((work / "pilot.json").read_text())["gate_passed"]:
            raise ValueError("Pilot gate did not pass")
        spent = tagging.VisionClient(API_CACHE, None).status()["charged_or_reserved_usd"]
        needed = len(selected.query("split == 'test'")) * 4 * tagging.RESERVE / 1_000_000
        if spent + needed > tagging.LIMIT / 1_000_000:
            raise ValueError("Remaining budget cannot cover every reserved shot")
        write_json(LOCK, freeze_values(work), exclusive=True)
        return
    rows = selected[selected.split.eq(args.split)]
    if args.split == "test":
        ensure_final(work)
    if getattr(args, "shot", None) and args.shot not in set(rows.shot_id):
        raise ValueError("Shot is outside the requested selection")
    if args.command == "prepare":
        prepare(work, rows, args.split, args.download)
    elif args.command == "record-review":
        record_review(work, args.split, args)
    elif args.command == "review-sheet":
        image = frames.review_sheet(
            frames.local_clip(work, args.shot), args.start, args.stop, args.step
        )
        if not cv2.imwrite(str(args.output), image):
            raise ValueError("Could not write the review sheet")
    elif args.command == "tag":
        tag_split(work, rows, args.split, reviewed_only=args.reviewed_only)
    elif args.command == "score":
        if args.split == "train":
            parser.error("Scoring requires validation or test")
        score(work, selected, args.split, exploratory=args.exploratory)


if __name__ == "__main__":
    main()
