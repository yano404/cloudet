"""Cylinder picks require points on the chosen shell."""

import numpy as np
import pytest

from cloudet.core.cylinder import Cylinder
from cloudet.core.picking import pick_cylinder_region, pick_cylinder_region_from_cylinder


@pytest.mark.parametrize("given_axis", [False, True])
def test_pick_with_too_few_shell_points_is_refused(given_axis):
    points = np.random.default_rng(8).uniform(-5, 5, (80, 3))
    neighbors = np.arange(len(points))
    with pytest.raises(ValueError, match="too few points in the shell"):
        if given_axis:
            cylinder = Cylinder(np.zeros(3), np.array([0, 0, 1]), 100)
            pick_cylinder_region_from_cylinder(points, neighbors, cylinder, shell_half_width_mm=1)
        else:
            pick_cylinder_region(points, np.zeros(3), neighbors, diameter_mm=100, shell_half_width_mm=1)
