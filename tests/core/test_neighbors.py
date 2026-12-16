import subprocess
import sys
from math import prod

import numpy as np
import pytest

from cloudet.core.neighbors import (
    VoxelHashGrid,
    depth_layers_along_ray,
    display_indices,
    display_xyz,
    resolve_display_backend,
    voxel_downsample_indices,
)
from cloudet.core.picking import PickParams
from cloudet.mark.plane_picking import pick_mark_plane


def test_radius_matches_bruteforce():
    random = np.random.default_rng(0)
    points = random.uniform(-100, 100, size=(50_000, 3))
    grid = VoxelHashGrid(points, cell_size=10.0)
    for _ in range(20):
        center = random.uniform(-100, 100, size=3)
        radius = random.uniform(1.0, 25.0)
        actual = np.sort(grid.radius_indices(center, radius))
        expected = np.flatnonzero(np.linalg.norm(points - center, axis=1) <= radius)
        assert np.array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_49_mm_cell_boundary_is_used_by_mark_pick(dtype):
    rng = np.random.default_rng(49)
    interior = np.c_[rng.uniform(70, 100, 250), rng.uniform(-8, 8, 250), np.zeros(250)]
    points = np.vstack(([[0., 0., 0.], [49., 0., 0.], [98., 0., 0.]], interior)).astype(dtype)
    center = np.array([98., 0., 0.])
    grid = VoxelHashGrid(points, cell_size=49.)
    expected = np.flatnonzero(np.linalg.norm(points - center, axis=1) <= 49.)

    picked = grid.radius_indices(center, 49.)
    np.testing.assert_array_equal(np.sort(picked), expected)
    assert 1 in picked and 0 not in picked
    if dtype is np.float64:
        just_inside = np.nextafter(49., np.inf)
        just_outside = np.nextafter(49., 0.)
        extended = np.vstack((points, [[just_inside, 0., 0.], [just_outside, 0., 0.]]))
        edge = VoxelHashGrid(extended, cell_size=49.).radius_indices(center, 49.)
        assert len(points) in edge and len(points) + 1 not in edge

    indices, plane, timings = pick_mark_plane(points, center, grid, PickParams(local_radius_mm=49.), "numpy", 0.)
    assert len(indices) > 100
    assert abs(plane.normal[2]) == pytest.approx(1.)
    assert timings["n_neighbors"] == len(expected)


@pytest.mark.parametrize("coordinates,center,radius,expected", [
    ([[0, 0, 0], [4194304, 0, 0], [0, 2097151, 2097151]], [4194304, 0, 0], .25, [1]),
    ([[0, 0, 0], [1, 0, 0], [0, 4294967295, 4294967295]], [.5, 0, 0], .6, [0, 1]),
])
def test_wide_grid_returns_each_nearby_point_once_and_keeps_display_sources(coordinates, center, radius, expected):
    points = np.array(coordinates, dtype=float)
    grid = VoxelHashGrid(points, cell_size=1.)
    assert not grid.cacheable and grid.index_arrays() is None
    assert grid.radius_indices(center, radius).tolist() == expected
    assert voxel_downsample_indices(points, 1., compute_backend="numpy").tolist() == [0, 1, 2]
    np.testing.assert_array_equal(display_xyz(points, 1., 10, backend="numpy"), points)


def test_sparse_query_over_a_huge_box_compares_occupied_points_in_chunks(monkeypatch):
    points = np.array([[0., 0., 0.], [1., 1., 1.], [100_000_000., 100_000., 10.]])
    grid = VoxelHashGrid(points, cell_size=1.)
    assert grid.cacheable

    def no_unoccupied_box(*_args, **_kwargs):
        pytest.fail("The large sparse query must not enumerate its unoccupied cells")

    monkeypatch.setattr(np, "meshgrid", no_unoccupied_box)
    assert grid.radius_indices([0., 0., 0.], 1_000_000.).tolist() == [0, 1]


def test_query_bounds_keep_points_that_pass_the_float_distance_test():
    radius = .8
    lower = 1. - radius
    just_below = np.nextafter(lower, -np.inf)
    cell = lower - just_below
    points = np.array([[just_below, 0., 0.], [lower, 0., 0.], [lower - 8 * cell, 0., 0.]])
    center = np.array([1., 0., 0.])
    expected = np.flatnonzero(np.linalg.norm(points - center, axis=1) <= radius)
    assert expected.tolist() == [0, 1]
    grid = VoxelHashGrid(points, cell_size=cell)
    assert grid.cacheable
    assert sorted(grid.radius_indices(center, radius)) == expected.tolist()


def test_direct_radius_comparison_does_not_overflow_when_the_box_cannot_be_indexed():
    points = np.array([[0., 0., 0.], [1e200, 0., 0.], [1.5e200, 0., 0.]])
    grid = VoxelHashGrid(points, cell_size=1.)
    assert not grid.cacheable
    assert grid.radius_indices([0., 0., 0.], 1e200).tolist() == [0, 1]


def test_large_radius_matches_brute_force():
    """Query AABB larger than _MAX_QUERY_CELLS must not full-cloud allocate.

    Large radius slabbed matches bruteforce.
    """
    random = np.random.default_rng(1)
    points = random.uniform(-50, 50, size=(80_000, 3)).astype(np.float32)
    grid = VoxelHashGrid(points, cell_size=2.0)
    assert grid.points.dtype == np.float32
    center = np.zeros(3)
    radius = 40.0  # (40 cells)^3 ≫ 8000
    actual = np.sort(grid.radius_indices(center, radius))
    expected = np.flatnonzero(np.linalg.norm(points - center, axis=1) <= radius)
    assert np.array_equal(actual, expected)


def test_radius_outside_bbox():
    points = np.zeros((10, 3))
    grid = VoxelHashGrid(points, cell_size=1.0)
    assert len(grid.radius_indices([100, 100, 100], 5.0)) == 0
    assert len(grid.radius_indices([100, 100, 100], 200.0)) == 10


def test_voxel_downsample():
    random = np.random.default_rng(1)
    points = random.uniform(0, 10, size=(10_000, 3))
    indices = voxel_downsample_indices(points, 1.0)
    # at most 10^3 voxels, one point each
    assert len(indices) <= 1000
    # every voxel that has points is represented
    occupied_cells = np.floor((points - points.min(axis=0)) / 1.0).astype(np.int64)
    retained_cells = occupied_cells[indices]
    assert len(np.unique(occupied_cells, axis=0)) == len(np.unique(retained_cells, axis=0))
    # voxel_size=0 -> identity
    assert np.array_equal(voxel_downsample_indices(points, 0.0), np.arange(len(points)))


def test_display_indices_cap():
    random = np.random.default_rng(2)
    points = random.uniform(0, 1000, size=(200_000, 3))
    indices = display_indices(points, voxel_size=0.0, max_points=50_000)
    assert len(indices) == 50_000
    assert len(np.unique(indices)) == 50_000
    # deterministic
    repeated_indices = display_indices(points, voxel_size=0.0, max_points=50_000)
    assert np.array_equal(indices, repeated_indices)


def test_ray_layers_separate_surfaces():
    """Depth layers along ray separates overlapping surfaces."""

    random = np.random.default_rng(0)
    # Three parallel planes along z, viewed from -z.
    front = np.column_stack([
        random.uniform(-20, 20, 2_000),
        random.uniform(-20, 20, 2_000),
        random.normal(100.0, 0.2, 2_000),
    ])
    middle = np.column_stack([
        random.uniform(-20, 20, 2_000),
        random.uniform(-20, 20, 2_000),
        random.normal(250.0, 0.2, 2_000),
    ])
    back = np.column_stack([
        random.uniform(-20, 20, 2_000),
        random.uniform(-20, 20, 2_000),
        random.normal(400.0, 0.2, 2_000),
    ])
    points = np.vstack([front, middle, back])
    origin = np.array([0.0, 0.0, 0.0])
    direction = np.array([0.0, 0.0, 1.0])
    layers = depth_layers_along_ray(
        points, origin, direction, cylinder_radius_mm=5.0, gap_mm=20.0, min_points=50
    )
    assert len(layers) == 3
    depths = [L["depth_mm"] for L in layers]
    assert depths == sorted(depths)
    assert abs(depths[0] - 100) < 5
    assert abs(depths[1] - 250) < 5
    assert abs(depths[2] - 400) < 5
    # Seeds sit on each plane
    assert abs(layers[0]["seed"][2] - 100) < 2
    assert abs(layers[2]["seed"][2] - 400) < 2


def test_sparse_front_layer_wins():
    """A click must land on the visible surface, not the denser one behind it.

    Point clouds render as isolated dots, so the VTK hit often slips through
    the gaps onto a back face; layer 0 must still be the near surface.

    Front layer wins even when sparser than the back.
    """

    random = np.random.default_rng(1)
    sparse_front = np.column_stack([
        random.uniform(-10, 10, 120),
        random.uniform(-10, 10, 120),
        random.normal(50.0, 0.1, 120),
    ])
    dense_back = np.column_stack([
        random.uniform(-10, 10, 20_000),
        random.uniform(-10, 10, 20_000),
        random.normal(600.0, 0.1, 20_000),
    ])
    points = np.vstack([sparse_front, dense_back])
    layers = depth_layers_along_ray(
        points,
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        cylinder_radius_mm=6.0,
        gap_mm=20.0,
        min_points=10,
    )
    assert len(layers) == 2
    assert abs(layers[0]["seed"][2] - 50) < 2
    assert layers[0]["n_points"] < layers[1]["n_points"]


def test_ignores_points_behind_camera():
    """Points behind the camera are ignored."""

    random = np.random.default_rng(2)
    behind = np.column_stack([
        random.uniform(-5, 5, 500),
        random.uniform(-5, 5, 500),
        random.normal(-200.0, 0.1, 500),
    ])
    ahead = np.column_stack([
        random.uniform(-5, 5, 500),
        random.uniform(-5, 5, 500),
        random.normal(300.0, 0.1, 500),
    ])
    layers = depth_layers_along_ray(
        np.vstack([behind, ahead]),
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        cylinder_radius_mm=6.0,
        gap_mm=20.0,
        min_points=10,
    )
    assert len(layers) == 1
    assert abs(layers[0]["depth_mm"] - 300) < 5


def _oblique_surface(t_start, t_end, step, random):
    """One flat surface seen so obliquely that decimation spaces it along t."""
    t = np.arange(t_start, t_end, step)
    return np.column_stack([
        random.normal(0.0, 0.3, len(t)),
        random.normal(0.0, 0.3, len(t)),
        t,
    ])


def test_adaptive_gap_keeps_oblique_surface():
    """A fixed gap shatters a coarsely sampled surface into phantom layers.

    Adaptive gap keeps one oblique surface whole.
    """

    random = np.random.default_rng(7)
    points = _oblique_surface(100.0, 400.0, 12.0, random)
    args = (points, np.zeros(3), np.array([0.0, 0.0, 1.0]))

    shattered = depth_layers_along_ray(
        *args, cylinder_radius_mm=6.0, gap_mm=8.0, min_points=1
    )
    assert len(shattered) == len(points)

    whole = depth_layers_along_ray(*args, cylinder_radius_mm=6.0, min_points=6)
    assert len(whole) == 1
    assert whole[0]["n_points"] == len(points)


def test_adaptive_gap_splits_separate_faces():
    """Adaptive gap still splits genuinely separated surfaces."""

    random = np.random.default_rng(8)
    points = np.vstack([
        _oblique_surface(100.0, 250.0, 12.0, random),
        _oblique_surface(900.0, 1050.0, 12.0, random),
    ])
    layers = depth_layers_along_ray(
        points,
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        cylinder_radius_mm=6.0,
        min_points=6,
    )
    assert len(layers) == 2
    assert layers[1]["depth_mm"] - layers[0]["depth_mm"] > 500


def test_display_xyz_numpy_matches_indices():

    random = np.random.default_rng(4)
    points = random.uniform(0, 50, size=(20_000, 3))
    xyz = display_xyz(points, voxel_size=1.0, max_points=5_000, backend="numpy")
    indices = display_indices(points, voxel_size=1.0, max_points=5_000)
    assert xyz.shape == (len(indices), 3)
    assert np.allclose(xyz, points[indices])


def test_resolve_display_backend_auto():

    resolved = resolve_display_backend("auto")
    assert resolved in ("numpy", "open3d", "cupy")
    assert resolve_display_backend("numpy") == "numpy"


def test_display_xyz_open3d():
    pytest.importorskip("open3d")

    assert resolve_display_backend("open3d") == "open3d"
    random = np.random.default_rng(5)
    points = random.uniform(0, 20, size=(30_000, 3))
    xyz = display_xyz(points, voxel_size=1.0, max_points=10_000, backend="open3d")
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    assert 0 < len(xyz) <= 10_000


def test_query_batches_large_cell_boxes(monkeypatch):
    """A query spanning many cells does not allocate its whole box at once."""
    points = np.random.default_rng(4).uniform(-100, 100, size=(20_000, 3))
    grid = VoxelHashGrid(points, cell_size=1.0)
    radius = 19.0
    cells_at_once = []
    meshgrid = np.meshgrid

    def observed_grid(*axes, **kwargs):
        cells_at_once.append(prod(map(len, axes)))
        return meshgrid(*axes, **kwargs)

    monkeypatch.setattr(np, "meshgrid", observed_grid)
    grid.radius_indices(np.zeros(3), radius)

    assert len(cells_at_once) > 1
    assert max(cells_at_once) < (2 * radius + 1) ** 3


def test_from_arrays_roundtrip_queries():
    random = np.random.default_rng(5)
    points = random.uniform(-50, 50, size=(8_000, 3))
    grid = VoxelHashGrid(points, cell_size=5.0)
    restored = VoxelHashGrid.from_arrays(points, **grid.index_arrays())
    assert restored.cell_size == grid.cell_size
    assert np.array_equal(restored.index_arrays()["order"], grid.index_arrays()["order"])
    center = np.array([1.0, -2.0, 3.0])
    assert np.array_equal(
        np.sort(restored.radius_indices(center, 8.0)),
        np.sort(grid.radius_indices(center, 8.0)),
    )


def test_from_arrays_rejects_stale_origin():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    grid = VoxelHashGrid(points, cell_size=1.0)
    arrays = grid.index_arrays()
    arrays["origin"] = arrays["origin"] + 10.0
    with pytest.raises(ValueError, match="origin"):
        VoxelHashGrid.from_arrays(points, **arrays)


def test_auto_display_avoids_open3d():
    """Resolving "auto" must not pay for ``import open3d`` (1-2 s on the first scan switch).

    Auto display backend does not import open3d.
    """

    code = (
        "import sys\n"
        "from cloudet.core.neighbors import resolve_display_backend\n"
        "r = resolve_display_backend('auto')\n"
        "assert r in ('numpy', 'cupy'), r\n"
        "assert 'open3d' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
