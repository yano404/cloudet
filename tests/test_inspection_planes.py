"""Measure a possible split with the complete support of both planes."""

import numpy as np
import pytest

from cloudet.measure.face_selection_frame import FaceSelectionFrame
from cloudet.measure.inspection import FacePatch
from cloudet.measure.inspection_planes import split_difference


def _panel(positive, points_per_block):
    rng = np.random.default_rng(17 if positive else 39)
    block_centres = [(x, y) for x in (25, 75, 125, 175) for y in (-75, -25, 25, 75)]
    uv = np.vstack([rng.uniform(-5, 5, size=(points_per_block, 2)) + centre for centre in block_centres])
    if not positive:
        uv[:, 0] *= -1
    height = rng.normal(0, 0.015, len(uv))
    if positive:
        height += 1.4 + 0.003 * uv[:, 1]
    return np.column_stack((uv, height))


def test_thinning_the_points_can_remove_the_support_for_a_split():
    origin = np.zeros(3)
    frame = FaceSelectionFrame(origin, np.array([1., 0., 0.]), np.array([0., 1., 0.]), origin)
    patch = FacePatch(np.array([[False], [True]]), np.array([-200., 0., 200.]), np.array([-100., 100.]), 1.4, .5)
    dense, sparse = _panel(False, 180), _panel(True, 60)

    distance, tilt = split_difference(patch, (dense, sparse), frame, 3)

    assert distance == pytest.approx(1.4, abs=0.005)
    assert tilt == pytest.approx(3, abs=0.05)
    assert split_difference(patch, (dense[::2], sparse[::2]), frame, 3) is None
