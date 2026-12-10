"""Video spot-check of the tracking features, as fixed in docs/h1_tracking_video_check.md.

python -m scripts.h1_tracking_video_check sheets    # blind contact sheets + sealed key
python -m scripts.h1_tracking_video_check compare   # after references.json is committed
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nba_shots import basketevent as be
from nba_shots.common import write_json
from scripts import h1_round4 as r4

VIDEOS = Path("data/basketevent")
WORK = Path("artifacts/h1_tracking_video")
REPORT = Path("reports/basketevent_h1_tracking_video")
BACK, STEP, TILE, COLS = 75, 3, 300, 6


def sample() -> pd.DataFrame:
    """Development shots whose clip video is available locally."""
    vids = {
        p.relative_to(VIDEOS).with_suffix(".json").as_posix() for p in VIDEOS.glob("test/*/*.mp4")
    }
    shots = r4.dev_shots()
    feats = pd.read_parquet(
        r4.COHORT / "box_features.parquet", columns=["shot_id", "clip", "release_frame"]
    )
    cohort = r4.models.select_shots(shots.merge(feats, on="shot_id"), r4.CONFIG)
    return cohort.loc[cohort["clip"].isin(vids), ["shot_id", "game_id", "clip", "release_frame"]]


def read_frames(path: Path, wanted: list[int]) -> dict[int, np.ndarray]:
    """Decode just the ``wanted`` frame indices of a clip into a dict."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    out, i, want = {}, 0, set(wanted)
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = frame
            want.discard(i)
        i += 1
    cap.release()
    return out


def sheet(path: Path, shooter: np.ndarray, r: int) -> np.ndarray:
    """Contact sheet of pre-release frames (every ``STEP`` up to release) with the shooter box."""
    import cv2

    frames = list(range(max(0, r - BACK), r + 1, STEP))
    if frames[-1] != r:
        frames.append(r)
    images = read_frames(path, frames)
    tiles, last = [], None
    for f in frames:
        img = images.get(f)
        box = shooter[f] if f < len(shooter) and np.isfinite(shooter[f]).all() else last
        tile = np.zeros((TILE, TILE, 3), np.uint8)
        if img is not None and box is not None:
            last = box
            x, y, w, h = box
            cx, cy, side = x + w / 2, y + h / 2, 2.5 * h
            x0, y0 = int(cx - side / 2), int(cy - side / 2)
            pad = int(side)
            big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            cv2.rectangle(
                big,
                (int(x) + pad, int(y) + pad),
                (int(x + w) + pad, int(y + h) + pad),
                (0, 255, 0),
                2,
            )
            crop = big[y0 + pad : y0 + pad + int(side), x0 + pad : x0 + pad + int(side)]
            if crop.size:
                tile = cv2.resize(crop, (TILE, TILE))
        cv2.putText(tile, f"{f - r:+d}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(tile)
    while len(tiles) % COLS:
        tiles.append(np.zeros((TILE, TILE, 3), np.uint8))
    rows = [np.hstack(tiles[i : i + COLS]) for i in range(0, len(tiles), COLS)]
    return np.vstack(rows)


def sheets() -> None:
    """Write one blinded contact sheet per sampled shot in random order and seal the sheet-to-shot
    key
    in ``WORK/sealed_key.json``.
    """
    import cv2

    out = WORK / "sheets"
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    out.mkdir(parents=True)
    shots = sample().sort_values("shot_id").reset_index(drop=True)
    order = np.random.default_rng(42).permutation(len(shots))
    key = {}
    labels = r4.DevLabels(set(shots["game_id"]))
    for n, i in enumerate(order, start=1):
        row = shots.loc[i]
        sid = f"S{n:02d}"
        clip = labels(row["game_id"])[row["clip"]]
        shooter = be.steady_causal(be.boxes(clip[r4.shooter_keys(clip)[0]]))
        video = VIDEOS / row["clip"].replace(".json", ".mp4")
        cv2.imwrite(str(out / f"{sid}.jpg"), sheet(video, shooter, int(row["release_frame"])))
        key[sid] = row["shot_id"]
    write_json(WORK / "sealed_key.json", key)
    print(f"{len(key)} sheets in {out}")


def compare() -> None:
    """Unseal the key and compare the human references for each sheet with the tracking features;
    writes ``comparison.csv`` and ``summary.json`` to ``REPORT``.
    """
    refs = json.loads((REPORT / "references.json").read_text())
    key = json.loads((WORK / "sealed_key.json").read_text())
    t = pd.read_parquet("artifacts/h1_tracking/tracking_safe.parquet").set_index("shot_id")
    rows = []
    for sid, ref in refs.items():
        f = t.loc[key[sid]]
        rows.append(
            {
                "sheet": sid,
                "shot_id": key[sid],
                "ref_cs": ref["catch_and_shoot"],
                "ref_dribbles": ref["dribbles"],
                "feat_cs": "yes" if f["catch_and_shoot3"] == 1 else "no",
                "feat_dribbles": int(min(f["box_dribbles3"], 3)),
                "touch_s3": float(f["touch_s3"]),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "comparison.csv", index=False)
    cs = table.loc[table.ref_cs.isin(["yes", "no"])]
    agree = float((cs.ref_cs == cs.feat_cs).mean())
    from sklearn.metrics import cohen_kappa_score

    kappa = float(cohen_kappa_score(cs.ref_cs, cs.feat_cs))
    dr = table.loc[table.ref_dribbles.ne("unclear")].copy()
    dr["ref_n"] = dr.ref_dribbles.replace({"3+": 3}).astype(int)
    within1 = float(((dr.ref_n - dr.feat_dribbles).abs() <= 1).mean())
    exact = float((dr.ref_n == dr.feat_dribbles).mean())
    result = {
        "protocol": "docs/h1_tracking_video_check.md",
        "sheets": len(table),
        "catch_and_shoot": {
            "clear": len(cs),
            "agreement": agree,
            "kappa": kappa,
            "confusion": pd.crosstab(cs.ref_cs, cs.feat_cs).to_dict(),
        },
        "dribbles": {
            "clear": len(dr),
            "within_1": within1,
            "exact": exact,
            "confusion": pd.crosstab(dr.ref_n, dr.feat_dribbles).to_dict(),
        },
        "pass": bool(agree >= 0.75 and within1 >= 0.75),
    }
    write_json(REPORT / "summary.json", r4.clean(result))
    print(table.to_string())
    print(json.dumps(r4.clean(result), indent=1, default=str))


if __name__ == "__main__":
    {"sheets": sheets, "compare": compare}[sys.argv[1]]()
