"""The convex hull with interior points dropped first equals the plain monotone chain."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.core.residual_maps import _convex_hull_2d


def _reference(xy):
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) == 0:
        return pts.reshape(0, 2)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    pts = pts[keep]
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _ring(rng):
    angles = rng.uniform(0, 2 * np.pi, 20_000)
    return 50 * np.c_[np.cos(angles), np.sin(angles)] + rng.normal(0, 0.01, (20_000, 2))


def _grid(_rng):
    return np.stack(np.meshgrid(np.arange(200.0), np.arange(100.0)), -1).reshape(-1, 2)


def _duplicated_grid(rng):
    grid = _grid(rng)
    return np.r_[grid, grid]


def _sliver(rng):
    along = rng.uniform(0, 300, (40_000, 1))
    return np.c_[along, along * 0.2 + rng.normal(0, 1e-3, along.shape)]


@pytest.mark.parametrize("make_points", [
    pytest.param(lambda rng: rng.uniform(-100, 100, (80_000, 2)), id="square"),
    pytest.param(lambda rng: rng.normal(0, 30, (50_000, 2)), id="blob"),
    pytest.param(_ring, id="ring"),
    pytest.param(_grid, id="grid"),
    pytest.param(_duplicated_grid, id="duplicates"),
    pytest.param(_sliver, id="sliver"),
    pytest.param(lambda rng: rng.uniform(0, 1, (10, 2)), id="small"),
])
def test_matches_monotone_chain(make_points):
    """Hull matches the plain monotone chain."""
    xy = make_points(np.random.default_rng(0))
    assert np.array_equal(_convex_hull_2d(xy), _reference(xy))
