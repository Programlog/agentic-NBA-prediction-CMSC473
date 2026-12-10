"""Vision-model annotation of possession and contest, as fixed in docs/h1_vlm_annotation.md.

    python -m scripts.h1_vlm_annotation download          # pinned videos for the sample
    python -m scripts.h1_vlm_annotation sheets            # blind sheets + sealed key
    python -m scripts.h1_vlm_annotation calibrate MODEL   # 31 spot-check sheets vs references
    python -m scripts.h1_vlm_annotation annotate          # the sample, with the passing model
    python -m scripts.h1_vlm_annotation analyze           # after all labels are saved

Development games only. The OpenRouter key is read from .env and never logged; every call's
reported cost goes to a ledger and the run stops at the cumulative cap.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from nba_shots import basketevent as be
from nba_shots.common import write_json
from scripts import h1_round4 as r4
from scripts import h1_tracking_video_check as vc

REPO = "zaywas/BasketEvent"
REV = "5b9f19af1ae531a7498893e54dff9eee8b8e4c04"
VIDEOS = Path("data/basketevent_5b9f19af")
WORK = Path("artifacts/h1_vlm")
REPORT = Path("reports/basketevent_h1_vlm")
CAL_SHEETS = Path("artifacts/h1_tracking_video/sheets")
CAL_REFS = Path("reports/basketevent_h1_tracking_video/references.json")
CAP_USD = 4.00
N_TRAIN = 200
URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = ["google/gemini-2.5-flash", "google/gemini-2.5-pro"]

PROMPT = """This image is a contact sheet from an NBA broadcast clip. Each tile is one video \
frame (25 frames per second; every 3rd frame is shown, so tiles are 0.12 s apart), cropped \
around the SHOOTER, whose body is outlined by a green box. The yellow number on each tile is \
the frame offset from the moment the shooter releases a jump shot (+0 = release; -75 = 3 s \
before). Read the tiles in order, left to right, top to bottom. Some tiles may be black (before \
the clip starts), and the box can occasionally jump to another player for a few tiles.

Answer three questions about the green-boxed shooter:

1. catch_and_shoot: "yes" if the shooter receives the ball within the last second (or less) \
before release and shoots without dribbling; "no" if they dribble or hold it longer; \
"unclear" otherwise.
2. dribbles: number of bounces by the shooter visible in the 3 s window: "0", "1", "2", "3+", \
or "unclear".
3. contest: how closely the nearest defender guards the shooter at release (the last tiles): \
"open", "contested" or "heavily_contested".

Answer only with the JSON object."""

SCHEMA = {
    "type": "object",
    "properties": {
        "catch_and_shoot": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "dribbles": {"type": "string", "enum": ["0", "1", "2", "3+", "unclear"]},
        "contest": {"type": "string", "enum": ["open", "contested", "heavily_contested"]},
    },
    "required": ["catch_and_shoot", "dribbles", "contest"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- sample and video (no outcomes)


def sample() -> pd.DataFrame:
    """All validation and 200 random training jump shots with video at REV, minus local clips."""
    from huggingface_hub import HfApi

    files = set(HfApi().list_repo_files(REPO, repo_type="dataset", revision=REV))
    shots = r4.dev_shots()[["shot_id", "game_id", "split", "shot_family", "blocked"]]
    feats = pd.read_parquet(
        r4.COHORT / "box_features.parquet", columns=["shot_id", "clip", "release_frame"]
    )
    d = r4.models.select_shots(shots.merge(feats, on="shot_id"), r4.CONFIG)
    d = d.assign(mp4=d["clip"].str.replace(".json", ".mp4", regex=False))
    d = d.loc[d["mp4"].isin(files)]
    local = {p.relative_to(vc.VIDEOS).as_posix() for p in vc.VIDEOS.glob("test/*/*.mp4")}
    d = d.loc[~d["mp4"].isin(local)].sort_values("shot_id")
    val = d.loc[d["split"].eq("validation")]
    train = d.loc[d["split"].eq("train")]
    pick = np.random.default_rng(42).choice(len(train), size=N_TRAIN, replace=False)
    return pd.concat([val, train.iloc[np.sort(pick)]], ignore_index=True)


def download() -> None:
    """Download the sampled clips at the pinned dataset revision and save ``sample.csv``."""
    from huggingface_hub import hf_hub_download

    chosen = sample()
    WORK.mkdir(parents=True, exist_ok=True)
    chosen.to_csv(WORK / "sample.csv", index=False)
    for i, mp4 in enumerate(chosen["mp4"], start=1):
        if not (VIDEOS / mp4).exists():
            hf_hub_download(REPO, mp4, repo_type="dataset", revision=REV, local_dir=VIDEOS)
        if i % 50 == 0:
            print(f"{i}/{len(chosen)}", flush=True)
    print(f"{len(chosen)} videos in {VIDEOS}: {chosen['split'].value_counts().to_dict()}")


def sheets() -> None:
    """Write blinded contact sheets for the sample and seal the sheet-to-shot key."""
    import cv2

    out = WORK / "sheets"
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    out.mkdir(parents=True)
    chosen = pd.read_csv(WORK / "sample.csv", dtype={"game_id": str})
    order = np.random.default_rng(42).permutation(len(chosen))
    labels = r4.DevLabels(set(chosen["game_id"]))
    key, cache = {}, {}
    for n, i in enumerate(order, start=1):
        row = chosen.loc[i]
        sid = f"V{n:03d}"
        if row["game_id"] not in cache:
            cache.clear()
            cache[row["game_id"]] = labels(row["game_id"])
        clip = cache[row["game_id"]][row["clip"]]
        shooter = be.steady_causal(be.boxes(clip[r4.shooter_keys(clip)[0]]))
        image = vc.sheet(VIDEOS / row["mp4"], shooter, int(row["release_frame"]))
        cv2.imwrite(str(out / f"{sid}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        key[sid] = row["shot_id"]
    write_json(WORK / "sealed_key.json", key)
    print(f"{len(key)} sheets in {out}")


# ---------------------------------------------------------------- the vision model, with a ledger


def load_key() -> str:
    """Return the OpenRouter API key from ``.env`` (preferred) or the environment.

    Raises RuntimeError if neither defines ``OPENROUTER_API_KEY``.
    """
    for line in Path(".env").read_text(encoding="utf-8-sig").splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    value = os.environ.get("OPENROUTER_API_KEY")
    if not value:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return value


def spent() -> float:
    """Total USD recorded in the call ledger so far (enforces the budget cap)."""
    ledger = WORK / "ledger.jsonl"
    if not ledger.exists():
        return 0.0
    return sum(json.loads(line)["cost_usd"] for line in ledger.read_text().splitlines() if line)


def ask(model: str, image: Path, session: requests.Session, key: str) -> dict:
    """Send one contact sheet to an OpenRouter vision ``model`` and return its parsed JSON answer.

    Every call's cost is appended to the ledger; raises RuntimeError once the ``CAP_USD`` budget is
    reached or the request keeps failing.
    """
    if spent() >= CAP_USD:
        raise RuntimeError(f"budget cap reached: ${spent():.4f} >= ${CAP_USD:.2f}")
    data = base64.b64encode(image.read_bytes()).decode()
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 2000,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "annotation", "strict": True, "schema": SCHEMA},
        },
        "reasoning": {"effort": "low"},
        "usage": {"include": True},
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(5):
        try:
            resp = session.post(URL, json=payload, headers=headers, timeout=(10, 180))
        except requests.RequestException:
            if attempt == 4:
                raise
        else:
            if resp.status_code not in {408, 429, 500, 502, 503, 504}:
                resp.raise_for_status()
                body = resp.json()
                usage = body.get("usage") or {}
                cost = float(usage.get("cost") or 0.0)
                with (WORK / "ledger.jsonl").open("a") as f:
                    f.write(
                        json.dumps({"sheet": image.stem, "model": model, "cost_usd": cost}) + "\n"
                    )
                content = body["choices"][0]["message"]["content"]
                start, end = content.find("{"), content.rfind("}")
                out = json.loads(content[start : end + 1])
                return {
                    **out,
                    "cost_usd": cost,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                }
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError("request failed")


def label_sheets(model: str, folder: Path, ids: list[str], name: str) -> dict:
    """Labels for each sheet, cached so a rerun resumes and never pays twice."""
    path = WORK / f"labels_{name}_{model.replace('/', '_')}.json"
    labels = json.loads(path.read_text()) if path.exists() else {}
    session, key = requests.Session(), load_key()
    for i, sid in enumerate(ids, start=1):
        if sid in labels:
            continue
        try:
            labels[sid] = ask(model, folder / f"{sid}.jpg", session, key)
        except RuntimeError as error:
            if "budget" in str(error):
                print(error)
                break
            labels[sid] = {"error": str(error)}
        except Exception as error:
            labels[sid] = {"error": f"{type(error).__name__}: {error}"}
        path.write_text(json.dumps(labels, indent=1))
        if i % 25 == 0:
            print(f"{i}/{len(ids)} spent ${spent():.4f}", flush=True)
    return labels


def dribble_n(value: str) -> int | None:
    """Parse a dribble answer (``"3+"`` -> 3); None for unclear or missing."""
    return None if value in (None, "unclear") else int(str(value).rstrip("+"))


def calibrate(model: str) -> None:
    """Label the calibration sheets with ``model`` and score them against the human references; the
    result (including ``pass``) is written to ``REPORT``.
    """
    WORK.mkdir(parents=True, exist_ok=True)
    refs = json.loads(CAL_REFS.read_text())
    labels = label_sheets(model, CAL_SHEETS, sorted(refs), "calibration")
    rows = []
    for sid, ref in refs.items():
        lab = labels.get(sid, {})
        rows.append(
            {
                "sheet": sid,
                "ref_cs": ref["catch_and_shoot"],
                "vlm_cs": lab.get("catch_and_shoot"),
                "ref_dr": dribble_n(ref["dribbles"]),
                "vlm_dr": dribble_n(lab.get("dribbles")),
                "vlm_contest": lab.get("contest"),
                "error": lab.get("error"),
            }
        )
    t = pd.DataFrame(rows)
    cs = t.loc[t.ref_cs.isin(["yes", "no"]) & t.vlm_cs.isin(["yes", "no"])]
    dr = t.dropna(subset=["ref_dr", "vlm_dr"])
    cs_agree = float((cs.ref_cs == cs.vlm_cs).mean())
    dr_within = float(((dr.ref_dr - dr.vlm_dr).abs() <= 1).mean())
    result = {
        "model": model,
        "sheets": len(t),
        "errors": int(t["error"].notna().sum()),
        "catch_and_shoot": {"clear_both": len(cs), "agreement": cs_agree},
        "dribbles": {
            "clear_both": len(dr),
            "within_1": dr_within,
            "exact": float((dr.ref_dr == dr.vlm_dr).mean()),
        },
        "pass": bool(cs_agree >= 0.8 and dr_within >= 0.8 and t["error"].isna().all()),
        "spent_usd_cumulative": spent(),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    t.to_csv(REPORT / f"calibration_{model.replace('/', '_')}.csv", index=False)
    write_json(REPORT / f"calibration_{model.replace('/', '_')}.json", result)
    print(t.to_string())
    print(json.dumps(result, indent=1))


def passing_model() -> str:
    """First model in ``MODELS`` that passed calibration; RuntimeError if none did."""
    for model in MODELS:
        path = REPORT / f"calibration_{model.replace('/', '_')}.json"
        if path.exists() and json.loads(path.read_text())["pass"]:
            return model
    raise RuntimeError("no model passed calibration; the plan stops here")


def annotate() -> None:
    """Label every sample sheet with the passing model."""
    model = passing_model()
    key = json.loads((WORK / "sealed_key.json").read_text())
    labels = label_sheets(model, WORK / "sheets", sorted(key), "sample")
    done = sum("error" not in v for v in labels.values())
    print(f"{model}: {done}/{len(key)} labelled, spent ${spent():.4f}")


# ---------------------------------------------------------------- analysis (outcomes read here)


def analyze() -> None:
    """Unseal the labels, compare them with the box-based tracking features and make rates, and
    write
    ``sample_labels.csv`` and ``summary.json`` to ``REPORT``. Refuses incomplete labels.
    """
    from scipy.stats import spearmanr

    model = passing_model()
    key = json.loads((WORK / "sealed_key.json").read_text())
    labels = json.loads((WORK / f"labels_sample_{model.replace('/', '_')}.json").read_text())
    if set(labels) != set(key):
        raise RuntimeError("annotation is incomplete; analysis waits for all labels")
    t = pd.read_parquet("artifacts/h1_tracking/tracking_safe.parquet")
    feats = pd.read_parquet("artifacts/h1_tracking/tracking.parquet")[["shot_id", "def_min_1s_bh"]]
    shots = r4.dev_shots()[["shot_id", "split", "y_true"]]
    rows = [
        {
            "sheet": sid,
            "shot_id": key[sid],
            **{k: v for k, v in lab.items() if k in SCHEMA["properties"] or k == "error"},
        }
        for sid, lab in labels.items()
    ]
    d = (
        pd.DataFrame(rows)
        .merge(t, on="shot_id")
        .merge(feats, on="shot_id")
        .merge(shots, on="shot_id")
    )
    d["vlm_dr"] = d["dribbles"].map(dribble_n)
    d["box_cs"] = np.where(d["catch_and_shoot3"].eq(1), "yes", "no")
    d["box_dr"] = d["box_dribbles3"].clip(upper=3)
    d.to_csv(REPORT / "sample_labels.csv", index=False)

    def agreement(frame: pd.DataFrame) -> dict:
        cs = frame.loc[frame.catch_and_shoot.isin(["yes", "no"])]
        dr = frame.dropna(subset=["vlm_dr"])
        ct = frame.loc[frame.contest.notna()]
        order = {"open": 0, "contested": 1, "heavily_contested": 2}
        return {
            "shots": len(frame),
            "cs_clear": len(cs),
            "cs_agreement": float((cs.catch_and_shoot == cs.box_cs).mean()),
            "cs_confusion_video_rows": pd.crosstab(cs.catch_and_shoot, cs.box_cs).to_dict(
                orient="index"
            ),
            "dribbles_clear": len(dr),
            "dribbles_within_1": float(((dr.vlm_dr - dr.box_dr).abs() <= 1).mean()),
            "dribbles_exact": float((dr.vlm_dr == dr.box_dr).mean()),
            "dribbles_spearman": float(spearmanr(dr.vlm_dr, dr.box_dr).statistic),
            "dribbles_confusion_video_rows": pd.crosstab(dr.vlm_dr, dr.box_dr).to_dict(
                orient="index"
            ),
            "contest_vs_def_min_spearman": float(
                spearmanr(ct.contest.map(order), ct.def_min_1s_bh, nan_policy="omit").statistic
            ),
            "def_min_median_by_contest": ct.groupby("contest").def_min_1s_bh.median().to_dict(),
        }

    def make_rates(frame: pd.DataFrame) -> dict:
        return {
            "by_vlm_catch_and_shoot": frame.groupby("catch_and_shoot")
            .y_true.agg(["size", "mean"])
            .to_dict(orient="index"),
            "by_box_catch_and_shoot": frame.groupby("box_cs")
            .y_true.agg(["size", "mean"])
            .to_dict(orient="index"),
            "by_vlm_dribbles": frame.groupby("dribbles")
            .y_true.agg(["size", "mean"])
            .to_dict(orient="index"),
            "by_box_dribbles": frame.groupby("box_dr")
            .y_true.agg(["size", "mean"])
            .to_dict(orient="index"),
            "by_vlm_contest": frame.groupby("contest")
            .y_true.agg(["size", "mean"])
            .to_dict(orient="index"),
        }

    result = {
        "protocol": "docs/h1_vlm_annotation.md",
        "model": model,
        "revision": REV,
        "label_errors": int(d["error"].notna().sum()) if "error" in d else 0,
        "label_distribution": {
            c: d[c].value_counts(dropna=False).to_dict()
            for c in ["catch_and_shoot", "dribbles", "contest"]
        },
        "agreement": {"all": agreement(d), **{s: agreement(g) for s, g in d.groupby("split")}},
        "make_rates": make_rates(d),
        "spent_usd_cumulative": spent(),
        "test_split_read": False,
    }
    write_json(REPORT / "summary.json", r4.clean(result))
    print(json.dumps(r4.clean(result), indent=1, default=str))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "calibrate":
        calibrate(sys.argv[2])
    else:
        {"download": download, "sheets": sheets, "annotate": annotate, "analyze": analyze}[
            command
        ]()
