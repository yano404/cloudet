"""pick_plane_region selects exactly the same points with the refit pool (no tolerance)."""

from __future__ import annotations

import numpy as np
import pytest

import cloudet.core.picking as picking
from cloudet.core.neighbors import VoxelHashGrid
from cloudet.core.picking import PickParams, pick_plane_region
from cloudet.core.plane_pick_candidates import sample_pick_indices


def _scene(seed: int, tilt: float, extent: float):
    """Two tilted coplanar slabs, a parallel one 2 mm away, a wall and clutter."""
    rng = np.random.default_rng(seed)
    n = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    u = np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    def slab(c, size, k, off=0.0, sigma=0.05):
        a = rng.uniform(-size, size, (k, 2))
        return c + a[:, :1] * u + a[:, 1:] * v + (off + rng.normal(0, sigma, (k, 1))) * n

    parts = [
        slab(np.zeros(3), 300, 60_000),
        slab(u * 700, 200, 30_000),  # coplanar, disconnected
        slab(np.zeros(3), 300, 20_000, off=2.0),  # parallel, 2 mm above
        slab(u * extent, 50, 5_000),  # far away: makes the bounding box large
        np.c_[rng.uniform(-400, 400, 20_000), rng.normal(350, 0.05, 20_000), rng.uniform(-50, 400, 20_000)],
        rng.uniform(-500, 500, (10_000, 3)),
    ]
    return np.vstack(parts), np.zeros(3)


def _pick(points, click, params, *, full_scans: bool):
    grid = VoxelHashGrid(points, cell_size=VoxelHashGrid.cell_size_for_radius(params.local_radius_mm))
    nb = grid.radius_indices(click, params.local_radius_mm)
    t = {}
    real = picking._SlabPool._covers
    if full_scans:  # the behavior before the pool: every refit scans every point
        picking._SlabPool._covers = lambda self, plane: False
    try:
        idx, plane = pick_plane_region(points, click, nb, params, compute_backend="numpy", timings=t)
    finally:
        picking._SlabPool._covers = real
    return idx, plane, t


@pytest.mark.parametrize("seed,tilt,extent", [(0, 0.0, 1_000.0), (1, 0.3, 5_000.0), (2, 1.2, 12_000.0), (3, 0.01, 20_000.0)])
@pytest.mark.parametrize("threshold", [0.3, 1.0])
def test_pool_matches_full_scan(seed, tilt, extent, threshold):
    """Pool selects exactly what full scans select."""
    points, click = _scene(seed, tilt, extent)
    params = PickParams(local_radius_mm=30.0, accumulate_threshold_mm=threshold, final_refit_rounds=5,
                        final_refit_tolerance=1e-6)
    idx_a, plane_a, t = _pick(points, click, params, full_scans=False)
    idx_b, plane_b, _ = _pick(points, click, params, full_scans=True)
    assert np.array_equal(idx_a, idx_b)  # same points, same order: no tolerance
    assert np.array_equal(plane_a.as_array(), plane_b.as_array())
    assert t["accumulate_full_scans"] >= 1


def test_out_of_pool_refit_reads_full_scan():
    """Pool falls back to a full scan when a refit moves too far."""
    points, _ = _scene(5, 0.2, 1_000.0)
    first = picking.Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    pool = picking._SlabPool(points, first, 1.0, 3.0)
    tilted = picking.Plane(np.array([0.05, 0.0, np.sqrt(1 - 0.05**2)]), 0.0)
    want = np.flatnonzero(tilted.distances(points) <= 1.0)
    assert np.array_equal(pool.select(tilted), want) and pool.n_full_scans == 2
    flipped = picking.Plane(-first.normal, -first.d)  # the same plane, opposite normal
    assert np.array_equal(pool.select(flipped), np.flatnonzero(first.distances(points) <= 1.0))
    assert pool.n_full_scans == 2


def test_bincount_counts_cells_like_add_at():
    rng = np.random.default_rng(0)
    iu, iv = rng.integers(0, 40, 10_000), rng.integers(0, 70, 10_000)
    ref = np.zeros((40, 70), dtype=np.int64)
    np.add.at(ref, (iu, iv), 1)
    got = np.bincount(iu * 70 + iv, minlength=40 * 70).reshape(40, 70)
    assert np.array_equal(ref, got)


def _sample_indices_reference(n, size, rng):
    size = int(min(size, n))
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    if size >= n:
        return np.arange(n, dtype=np.int64)
    if size * 8 < n:
        buf = np.empty(0, dtype=np.int64)
        while len(buf) < size:
            need = size - len(buf)
            draw = rng.integers(0, n, size=max(need * 2, need + 1024), dtype=np.int64)
            buf = np.unique(np.concatenate([buf, draw]))
        rng.shuffle(buf)
        return buf[:size]
    return rng.choice(n, size=size, replace=False).astype(np.int64, copy=False)


@pytest.mark.parametrize("n,size", [(10, 3), (1000, 100), (100_000, 5_000), (2_000_000, 240_000), (50, 50), (9, 0)])
def test_sample_indices_match_reference(n, size):
    """Sample indices matches the unique based reference."""
    for seed in range(3):
        got = sample_pick_indices(n, size, np.random.default_rng(seed))
        want = _sample_indices_reference(n, size, np.random.default_rng(seed))
        assert got.dtype == want.dtype and np.array_equal(got, want)


def test_off_pool_points_trigger_full_cloud():
    """Corner difference between margin and 3x margin: the pool would miss a point, so a full scan runs.

    A refit that reaches points outside the pool scans the whole cloud.
    """
    rng = np.random.default_rng(3)
    floor = np.c_[rng.uniform(0, 1000, (5000, 2)), rng.normal(0, 0.05, 5000)]
    tilt = 0.005  # the refit plane z = tilt * x: 5 mm above the first plane at x = 1000
    far = np.array([[1000.0, 0.0, 5.0]])  # on the refit plane, 5 mm (> 1 + 3) from the first
    points = np.vstack([floor, far])
    first = picking.Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    pool = picking._SlabPool(points, first, 1.0, 3.0)
    assert len(points) - 1 not in pool.pool
    n = np.array([-tilt, 0.0, 1.0])
    refit = picking.Plane(n / np.linalg.norm(n), 0.0)
    want = np.flatnonzero(refit.distances(points) <= 1.0)
    got = pool.select(refit)
    assert len(points) - 1 in want and np.array_equal(got, want)
    assert pool.n_full_scans == 2
