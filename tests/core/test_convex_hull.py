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


def _clouds():
    rng = np.random.default_rng(0)
    yield rng.uniform(-100, 100, (80_000, 2))  # square face
    yield rng.normal(0, 30, (50_000, 2))  # blob
    t = rng.uniform(0, 2 * np.pi, 20_000)
    yield np.c_[np.cos(t), np.sin(t)] * 50 + rng.normal(0, 0.01, (20_000, 2))  # ring: many hull points
    g = np.stack(np.meshgrid(np.arange(200.0), np.arange(100.0)), -1).reshape(-1, 2)
    yield g  # grid: collinear edges, exact ties
    yield np.r_[g, g]  # duplicates
    a = rng.uniform(0, 1, (40_000, 1))
    yield np.c_[a * 300, a * 300 * 0.2 + rng.normal(0, 1e-3, (40_000, 1))]  # thin sliver
    yield rng.uniform(0, 1, (10, 2))  # tiny


@pytest.mark.parametrize("k", range(7))
def test_matches_monotone_chain(k):
    """Hull matches the plain monotone chain."""
    xy = list(_clouds())[k]
    assert np.array_equal(_convex_hull_2d(xy), _reference(xy))
