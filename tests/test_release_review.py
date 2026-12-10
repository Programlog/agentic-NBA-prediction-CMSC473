"""Unit tests for the drawing helper of scripts/release_review.py."""

import numpy as np
import pytest

pytest.importorskip("cv2")

from scripts import release_review  # noqa: E402


def test_rectangle_draws_box_outline_in_colour():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    release_review.rectangle(image, np.array([10.0, 10.0, 20.0, 20.0]), (0, 0, 255))
    assert tuple(image[10, 20]) == (0, 0, 255)  # top edge
    assert tuple(image[20, 20]) == (0, 0, 0)  # interior stays empty


def test_rectangle_applies_crop_origin_and_scale():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    release_review.rectangle(
        image, np.array([20.0, 20.0, 10.0, 10.0]), (255, 0, 0), scale=2.0, origin=(10, 10)
    )
    assert tuple(image[20, 30]) == (255, 0, 0)  # (20-10)*2 = 20 is the top edge


def test_rectangle_ignores_missing_boxes():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    release_review.rectangle(image, np.array([np.nan, 1.0, 2.0, 2.0]), (255, 255, 255))
    assert not image.any()
