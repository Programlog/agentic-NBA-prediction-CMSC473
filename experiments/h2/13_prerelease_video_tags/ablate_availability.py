"""Compare the frozen video-tag arms with a clip-availability-only adjustment."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import scoring
from run import ROOT, frozen_selection, load_shots, validate_tag_records, write_json

ARMS = ("xgboost_calibrated", scoring.AVAILABILITY, "single", "multi")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    archive = ROOT / "results"
    reviews = json.loads((archive / "verified_118_reviews.json").read_text())
    cached = json.loads((archive / "verified_118_tags.json").read_text())
    selected = frozen_selection()
    train = selected[selected.split.eq("train")]
    validation = selected[selected.split.eq("validation")]
    train_tags = validate_tag_records(
        cached["train"], reviews["train"]["reviews"], train, "train", exploratory=True
    )
    validation_tags = validate_tag_records(
        cached["validation"],
        reviews["validation"]["reviews"],
        validation,
        "validation",
        exploratory=True,
    )
    shots = load_shots(["train", "validation"])
    models = scoring.fit(shots, train, train_tags, include_availability=True)
    predictions, metrics, _ = scoring.evaluate(shots, validation, validation_tags, models)
    predictions = predictions[predictions.model.isin(ARMS)]
    verified_ids = {
        shot
        for shot, review in reviews["validation"]["reviews"].items()
        if review["status"] == "verified"
    }
    verified = predictions[predictions.shot_id.isin(verified_ids)]
    result = {
        "exploratory": True,
        "n_verified_training": sum(
            r["status"] == "verified" for r in reviews["train"]["reviews"].values()
        ),
        "n_verified_validation": len(verified_ids),
        "availability_log_odds_coefficient": float(models[2][scoring.AVAILABILITY][0]),
        "metrics": [row for row in metrics if row["model"] in ARMS],
        "verified_validation_metrics": scoring.score_predictions(verified),
        "comparisons": [
            scoring.paired_comparison(predictions, baseline, candidate, repetitions=10_000, seed=42)
            for baseline, candidate in combinations(ARMS, 2)
        ],
    }
    write_json(args.output, result, exclusive=True)


if __name__ == "__main__":
    main()
