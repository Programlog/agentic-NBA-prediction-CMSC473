"""Build and verify the outcome-blind Experiment 13 selection."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
COHORT = Path("data/confirmation_v1/cohort")
ENGINEERING = Path("artifacts/confirmation_v1/audit_selection.csv")
HASHES = {
    "source_audit.json": "99bb6c43edd7c4b4068ebacbdc466934077f0dfb302b581359877d6ffe2e610d",
    "shots.parquet": "9e37c49f9b377ae46ae21160a3f59943ae71fb1524adc73dfbf717cb4d4f2cf5",
    "manifest.csv": "3be9fc16c3d44efbc52075ea7fc031d305b89e19b6ede4d5d09ca4ecaccf6335",
}
COUNTS = {"train": 96, "validation": 120, "test": 240}
KEYS = ["shot_id", "game_id", "split"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source():
    for name, expected in HASHES.items():
        if sha256(COHORT / name) != expected:
            raise ValueError(f"Source hash differs: {name}")


def selection():
    verify_source()
    manifest = pd.read_csv(COHORT / "manifest.csv", dtype=str)
    dates = pd.read_parquet(COHORT / "shots.parquet", columns=[*KEYS, "game_date"])
    data = manifest.merge(dates, on=KEYS, validate="one_to_one")
    if len(data) != len(manifest) or data.empty:
        raise ValueError("Source manifests differ or are empty")
    if data.groupby("game_id").split.nunique().max() != 1:
        raise ValueError("Game crosses splits")
    engineering = set(pd.read_csv(ENGINEERING, dtype=str).shot_id)
    if len(engineering) != 50 or not engineering <= set(
        data.query("split == 'validation'").shot_id
    ):
        raise ValueError("Engineering sample differs")
    warmup = sorted(data.query("split == 'train'").game_date.unique())[:2]
    data = data[~data.shot_id.isin(engineering) & ~data.game_date.isin(warmup)].copy()
    data["rank"] = data.shot_id.map(lambda key: hashlib.sha256(f"42:{key}".encode()).hexdigest())
    selected = pd.concat(
        data[data.split.eq(split)].sort_values("rank").groupby("game_id").head(n)
        for split, n in (("train", 8), ("validation", 12), ("test", 10))
    )
    if selected.groupby("split").size().to_dict() != COUNTS:
        raise ValueError("Unexpected frozen counts")
    return selected[[*KEYS, "game_date", "video"]].sort_values(KEYS).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    path = ROOT / "selection.csv"
    content = selection().to_csv(index=False)
    if args.freeze:
        with path.open("x") as stream:
            stream.write(content)
    elif path.read_text() != content:
        raise ValueError("Frozen selection differs")


if __name__ == "__main__":
    main()
