"""Candidate reuse follows the inputs used by the ray search."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cloudet.gui.common.viewport import PointerRay
from cloudet.gui.measure.pick_operations import PickView


@pytest.fixture
def view():
    ray = PointerRay(np.zeros(3), np.array([0., 0., 1.]), np.array([0., 1., 0.]))
    return PickView(ray, Path("survey"), {"scan": np.zeros((8, 3))}, {"scan": np.eye(4)}, 1, 11., "numpy")


@pytest.mark.parametrize("offset", (0., 50_000.))
def test_shifted_origin_requires_new_candidates(view, offset):
    previous = replace(view, ray=replace(view.ray, origin=np.array([offset, 0., 0.])))
    shifted = replace(previous, ray=replace(previous.ray, origin=np.array([offset - .1, 0., 0.])))

    assert not shifted.matches(previous)


def test_new_direction_requires_new_candidates(view):
    angled = replace(view, ray=replace(view.ray, direction=np.array([1e-9, 0., 1.])))

    assert not angled.matches(view)


def test_same_ray_keeps_candidates(view):
    ray = PointerRay(view.ray.origin.copy(), view.ray.direction.copy(), np.array([1., 0., 0.]))

    assert replace(view, ray=ray).matches(view)
