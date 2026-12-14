"""Unit tests for pure helpers and scoring logic in scripts/h1_bard_wasb_validate_colab.py."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import h1_bard_wasb_validate_colab as wasb


def test_attr_dict_and_caption_formatting():
    obj = wasb._attr({"a": {"b": [1, {"c": 2}]}})
    assert obj.a.b[1].c == 2

    row = SimpleNamespace(
        target_shooter="J. Doe",
        target_team="BOS",
        target_period=2,
        target_clock="04:12",
    )
    assert wasb.caption(row) == "TARGET: J. Doe (BOS), Q2 04:12"
    assert wasb.caption(SimpleNamespace()) == ""


def test_check_list_rejects_outcomes_cohort_overlap_and_smoke_violations(tmp_path, monkeypatch):
    monkeypatch.setattr(wasb, "REPORTS", tmp_path)
    pd.DataFrame(
        {"shot_id": ["s_cohort"], "clip_id": ["c_cohort"], "covers_earlier_fga": [False]}
    ).to_csv(tmp_path / "link_table.csv", index=False)
    pd.DataFrame(
        {"seq": [0, 12], "shot_id": ["s_prev0", "s_prev12"], "clip_id": ["c_prev0", "c_prev12"]}
    ).to_csv(tmp_path / "validation_clips.csv", index=False)

    good = pd.DataFrame({"shot_id": ["s_new"], "clip_id": ["c_new"]})
    wasb.check_list(good, smoke=False)

    with pytest.raises(RuntimeError, match="outcome column"):
        wasb.check_list(good.assign(y_true=[1]), smoke=False)

    with pytest.raises(RuntimeError, match="cohort shot"):
        wasb.check_list(pd.DataFrame({"shot_id": ["s_cohort"], "clip_id": ["c_x"]}), smoke=False)

    with pytest.raises(RuntimeError, match="already-processed"):
        wasb.check_list(
            pd.DataFrame({"shot_id": ["s_prev12"], "clip_id": ["c_prev12"]}), smoke=True
        )

    wasb.check_list(pd.DataFrame({"shot_id": ["s_prev0"], "clip_id": ["c_prev0"]}), smoke=True)


def test_write_template_and_score_compute_criteria(tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    clips = []
    for seq in range(25):
        sid = f"s{seq}"
        cid = f"c{seq}"
        action = "Pullup Jump Shot" if seq < 15 else "Driving Layup Shot"
        clips.append(
            {
                "seq": seq,
                "shot_id": sid,
                "clip_id": cid,
                "target_shooter": f"P{seq}",
                "target_team": "BOS",
                "target_period": 1,
                "target_clock": "10:00",
                "target_shot_id": sid,
                "target_action_type": action,
            }
        )
        rec = {
            "status": "ok" if seq < 22 else "no_release",
            "release_frame": 30 if seq < 22 else None,
            "release_frame_30fps": 15 if seq < 22 else None,
            "strip": f"{seq:02d}.png" if seq < 22 else "",
            "wasb_ball_rate": 0.8,
            "search_past_r2": False,
        }
        (clips_dir / f"{seq:02d}_{sid}.json").write_text(json.dumps(rec))

    clips_df = pd.DataFrame(clips)
    wasb.write_template(clips_df, tmp_path)
    template = pd.read_csv(tmp_path / "marking_template.csv", dtype=str).fillna("")
    assert len(template) == 25

    found_mask = template["release_found"] == "yes"
    template.loc[found_mask, "my_release_frame"] = "16"
    template.loc[found_mask, "shooter_correct"] = "yes"
    marks_path = tmp_path / "marks.csv"
    template.to_csv(marks_path, index=False)

    res = wasb.score(str(marks_path))
    assert res["all_pass"] is True
    assert res["release_found"] == "22 of 25"
    assert res["within_3_share"] == pytest.approx(1.0)
    assert res["descriptive_jump_targets"]["clips"] == 15
    assert res["descriptive_nonjump_targets"]["clips"] == 10
