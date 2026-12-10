"""Unit tests for the geometry helpers of scripts/h1_nsva_pose.py.

People are dicts with a ``box`` [x1, y1, x2, y2] and 17 COCO keypoints ``kp`` as [x, y, conf];
the ball is [x1, y1, x2, y2]. Image y grows downward. No video or model is used.
"""

import numpy as np
import pytest

from scripts import h1_nsva_pose as nsva


def person(wrists=((50, 100), (70, 100)), shoulders=((40, 80), (80, 80)), conf=0.9, box=None):
    """A person whose wrists and shoulders are at the given points; other joints invisible."""
    kp = np.zeros((17, 3))
    for index, point in zip(nsva.WRIST, wrists):
        kp[index] = [*point, conf]
    for index, point in zip(nsva.SHOULDER, shoulders):
        kp[index] = [*point, conf]
    return {"box": list(box or (0, 0, 100, 300)), "kp": kp.tolist()}


def ball_at(x, y, size=10):
    return [x - size / 2, y - size / 2, x + size / 2, y + size / 2]


def test_wrist_dists_skips_low_confidence_wrists():
    assert nsva.wrist_dists(person(), ball_at(50, 100)) == pytest.approx([0.0, 20.0])
    assert nsva.wrist_dists(person(conf=0.1), ball_at(50, 100)) == []


def test_iou_overlap_and_degenerate_boxes():
    assert nsva._iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(2 / 6)
    assert nsva._iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_match_requires_iou_of_at_least_0_3():
    people = [person(box=(0, 0, 10, 10)), person(box=(100, 100, 110, 110))]
    assert nsva.match(people, [101, 101, 111, 111]) == 1
    assert nsva.match(people, [50, 50, 60, 60]) is None
    assert nsva.match([], [0, 0, 1, 1]) is None


def test_holder_is_nearest_person_within_one_ball_width():
    near, far = person(wrists=((52, 100), (52, 100))), person(wrists=((200, 100), (200, 100)))
    frame = {"ball": ball_at(50, 100), "people": [far, near]}
    assert nsva.holder(frame) == 1


def test_holder_is_none_without_ball_or_close_wrist():
    assert nsva.holder({"ball": None, "people": [person()]}) is None
    far = person(wrists=((200, 100), (200, 100)))
    assert nsva.holder({"ball": ball_at(50, 100), "people": [far]}) is None


def test_separated_needs_ball_beyond_one_width_from_every_visible_wrist():
    assert nsva.separated(person(), ball_at(60, 40))
    assert not nsva.separated(person(), ball_at(52, 100))
    assert not nsva.separated(person(conf=0.1), ball_at(60, 40))  # no visible wrist


def test_above_shoulder_compares_ball_centre_to_highest_shoulder():
    assert nsva.above_shoulder(person(), ball_at(60, 70))
    assert not nsva.above_shoulder(person(), ball_at(60, 90))
    assert not nsva.above_shoulder(person(conf=0.1), ball_at(60, 10))
