"""Voxel lookup agrees with the exact signed coordinate tuples."""

from itertools import product

import numpy as np
import pytest

from cloudet.core import voxel_index
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.voxel_index import SurfaceBinIndex, group_surface_bins, group_voxels, surface_bin_coordinates, voxel_coordinates


@pytest.mark.parametrize("points", [
    [(0, 1, 0), (0, 0, 1_000_003), (-2, 1, -8), (0, 1, 0), (0, 1, 1)],
    [(-(1 << 63), 1, 0), (-(1 << 63) + 1, 1, 0), ((1 << 63) - 1, 1, 0), (0, 1, 1), (0, 1, 0)],
])
def test_voxel_grouping_and_neighbours_match_coordinate_tuples(points):
    coords = np.array(points, dtype=np.int64)
    expected = {position: index for index, position in enumerate(sorted(set(points)))}

    grouped = group_voxels(coords)

    assert grouped.index.coordinates.tolist() == [list(position) for position in expected]
    assert grouped.first_rows.tolist() == [points.index(position) for position in expected]
    assert grouped.membership.tolist() == [expected[position] for position in points]
    queries = [*points[::-1], (0, -1, 1), (1, 0, -1_000_003), (0, 0, 0)]
    assert grouped.index.locate(np.array(queries)).tolist() == [expected.get(position, -1) for position in queries]
    for offset in product((-1, 0, 1), repeat=3):
        wanted = [expected.get(tuple(coordinate + step for coordinate, step in zip(position, offset)), -1)
                  for position in expected]
        assert grouped.index.adjacent(np.array(offset)).tolist() == wanted
        assert grouped.index.adjacent(np.array(offset), rows=np.array([0, len(expected) - 1])).tolist() == [wanted[0], wanted[-1]]


def test_empty_voxel_index_reports_no_matches():
    grouped = group_voxels(np.empty((0, 3), dtype=np.int64))
    assert len(grouped.index) == grouped.membership.size == grouped.first_rows.size == 0
    assert grouped.index.locate(np.array([[0, 0, 0]])).tolist() == [-1]
    assert grouped.index.adjacent(np.array([0, 1, 0])).size == 0


def test_voxel_coordinates_use_floor_and_check_integer_limits_before_casting():
    assert voxel_coordinates(np.array([[-.25, 0., 2.25]]), 1.).tolist() == [[-1, 0, 2]]
    limit = float(1 << 63)
    last = np.nextafter(limit, 0.)
    assert voxel_coordinates(np.array([[-limit, last, 0.]]), 1.).tolist() == [[-(1 << 63), int(last), 0]]
    for outside in (limit, np.nextafter(-limit, -np.inf), np.inf, np.nan):
        with pytest.raises(CalculationRefused, match="voxel coordinate range"):
            voxel_coordinates(np.array([[outside, 0., 0.]]), 1.)
    with pytest.raises(CalculationRefused, match="voxel coordinate range"):
        voxel_coordinates(np.array([[1e300, 0., 0.]]), 1e-300)
    with pytest.raises(CalculationRefused, match="voxel size|Voxel size"):
        voxel_coordinates(np.zeros((1, 3)), 0.)
    with pytest.raises(CalculationRefused, match="voxel"):
        group_voxels(np.array([[1 << 63, 0, 0]], dtype=np.uint64))


def test_surface_bin_coordinates_distinguish_signed_boundaries_and_keep_order():
    width = 5.
    samples = np.array([[0., 0.], [width, -width], [-.1, .1], [np.nextafter(width, 0.), -width],
                        [width, -width]])
    coordinates = surface_bin_coordinates(samples, width)
    assert coordinates.tolist() == [[0, 0], [1, -1], [-1, 0], [0, -1], [1, -1]]
    bins, membership = group_surface_bins(coordinates)
    assert bins.tolist() == [[-1, 0], [0, -1], [0, 0], [1, -1]]
    assert membership.tolist() == [2, 3, 0, 1, 3]
    empty_bins, empty_membership = group_surface_bins(np.empty((0, 2), dtype=np.int64))
    assert empty_bins.shape == (0, 2) and not len(empty_membership)


@pytest.mark.parametrize("bins", [
    [[1, 1], [-1, 2], [1, -2], [-1, 1]],
    [[1, 1], [-1, 2], [1, -(1 << 36)], [-1, 1]],
    [[1, 1], [-1, 2], [1, -(1 << 28)], [-1, 1]],
])
def test_surface_bin_lookup_keeps_the_callers_order_and_misses_empty_cells(bins):
    uv = np.array([*bins[::-1], [0, 1], [1, 2], [2, -(1 << 40)]], dtype=float)
    index = SurfaceBinIndex(*np.array(bins, dtype=np.int64).T)

    assert index.positions(uv, 1.).tolist() == [3, 2, 1, 0, -1, -1, -1]
    assert SurfaceBinIndex([], []).positions(uv, 1.).tolist() == [-1] * len(uv)


def test_surface_bin_coordinates_do_not_merge_old_collision_or_wide_coordinates():
    coordinates = np.array([[0, -1048577], [1, -1048577], [2, 1 << 58], [2, 1 << 58], [0, 0]], dtype=np.int64)
    expected = np.unique(coordinates, axis=0, return_inverse=True)
    assert all(np.array_equal(a, b) for a, b in zip(expected, group_surface_bins(coordinates)))


def test_surface_bin_dense_memory_boundary_preserves_membership(monkeypatch):
    bins = np.array([[3, 0], [0, 0], [2, 0]])
    uv = np.array([[0.9, 0.], [1., 0.], [2., 0.], [3., 0.], [4., 0.]])
    allocated = []
    original = np.full

    def record_grid(shape, *args, **kwargs):
        if isinstance(shape, tuple) and len(shape) == 2:
            allocated.append(shape)
        return original(shape, *args, **kwargs)

    monkeypatch.setattr(np, "full", record_grid)
    budget = 4 * np.dtype(np.intp).itemsize
    monkeypatch.setattr(voxel_index, "_DENSE_SURFACE_INDEX_BYTES", budget)
    dense = SurfaceBinIndex(*bins.T).positions(uv, 1.)
    assert allocated == [(4, 1)]
    monkeypatch.setattr(voxel_index, "_DENSE_SURFACE_INDEX_BYTES", budget - 1)
    sparse = SurfaceBinIndex(*bins.T).positions(uv, 1.)
    assert allocated == [(4, 1)]
    assert dense.tolist() == sparse.tolist() == [1, -1, 2, 0, -1]
