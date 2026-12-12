"""Compare fitted surfaces at the points observed on either surface."""

import numpy as np
import pytest

from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.core.plane_opening import plane_opening
from cloudet.data.rules import RuleValues


@pytest.fixture
def panel_coordinates():
    coordinates = np.linspace(-170., 170., 65)
    return np.column_stack([axis.ravel() for axis in np.meshgrid(coordinates, coordinates)])


def panel(coordinates, heights):
    return np.column_stack((coordinates, np.broadcast_to(heights, len(coordinates))))


@pytest.mark.parametrize(("difference", "flag"), [(0.030, False), (0.080, True)])
def test_parallel_planes_use_the_opening_limit(panel_coordinates, difference, flag):
    first = panel(panel_coordinates, 0.)
    second = panel(panel_coordinates, difference)

    opening = plane_opening(first, second)

    assert opening.distance_mm == pytest.approx(difference)
    assert (opening.lower_mm > RuleValues().inspect_opening_mm) is flag


def test_crossing_planes_open_toward_the_edges(panel_coordinates):
    first = panel(panel_coordinates, 0.)
    second = panel(panel_coordinates, 0.002 * panel_coordinates[:, 0])

    opening = plane_opening(first, second)

    assert opening.distance_mm == pytest.approx(0.34, abs=0.001)


def test_the_opening_uses_observed_points_from_both_surfaces(panel_coordinates):
    first = panel(panel_coordinates, 0.)
    second_uv = panel_coordinates[np.abs(panel_coordinates[:, 0]) <= 80.]
    second = panel(second_uv, 0.002 * second_uv[:, 0])

    opening = plane_opening(first, second)

    assert opening.distance_mm == pytest.approx(0.34, abs=0.001)


@pytest.mark.parametrize("separation_mm", [0., 1., 60.])
def test_neighbouring_surfaces_are_compared_at_their_observed_points(panel_coordinates, separation_mm):
    first = panel(panel_coordinates, 0.)
    second = panel(panel_coordinates + np.array([340. + separation_mm, 0.]), 1.)

    assert plane_opening(first, second).distance_mm == pytest.approx(1.)


def test_a_sparse_strip_does_not_trigger_an_opening(panel_coordinates):
    first = panel(panel_coordinates, 0.)
    strip_uv = panel_coordinates[np.abs(panel_coordinates[:, 0]) <= 5.4]
    assert len(strip_uv) < MIN_SURFACE_POINTS

    assert plane_opening(first, panel(strip_uv, 1.)) is None


def test_the_opening_limit_subtracts_two_standard_deviations():
    from cloudet.core.plane_opening import PlaneOpening

    assert PlaneOpening(0.080, 0.020).lower_mm < RuleValues().inspect_opening_mm



def test_merge_fits_each_selected_surface_only_once(monkeypatch):
    from cloudet.core import plane_opening as openings
    from cloudet.mark.plane_merge import measure_openings

    grid = np.linspace(-80., 80., 45)
    uv = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    points = np.vstack([panel(uv, height) for height in (0., 0.2, 0.5)])
    supports = np.split(np.arange(len(points)), 3)
    fitted = []
    original = openings.fit_block_plane

    def fit(samples):
        fitted.append(samples)
        return original(samples)

    monkeypatch.setattr(openings, "fit_block_plane", fit)
    result = measure_openings(points, supports)

    assert len(result.measurements) == 3
    assert len(fitted) == len(supports)
