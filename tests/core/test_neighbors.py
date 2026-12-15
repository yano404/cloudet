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
