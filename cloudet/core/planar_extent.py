"""Convex outlines and oriented bounding rectangles of planar points."""

import numpy as np


# Below this size, scanning the full set is cheaper than filtering its interior.
_INTERIOR_FILTER_MIN_POINTS = 64

# Bound the hull used to orient a dense set without changing the full extent.
_ORIENTATION_SAMPLE_POINTS = 80_000


def _drop_interior(pts: np.ndarray) -> np.ndarray:
    """Points not strictly inside the polygon of the 8 extreme points (Akl–Toussaint).

    A point strictly inside a polygon whose corners are points of the set is
    never a hull vertex, so the hull of what is left is the same; the Python
    loop of the monotone chain then runs on a few hundred points, not 80k.
    """
    if len(pts) < _INTERIOR_FILTER_MIN_POINTS:
        return pts
    x, y = pts[:, 0], pts[:, 1]
    keys = (x, y, x + y, x - y)
    corners = []
    for k in keys:
        corners.append(int(np.argmin(k)))
        corners.append(int(np.argmax(k)))
    poly = pts[np.unique(corners)]
    center = poly.mean(axis=0)
    angles = np.arctan2(poly[:, 1] - center[1], poly[:, 0] - center[0])
    poly = poly[np.argsort(angles)]  # counter-clockwise
    if len(poly) < 3:
        return pts
    inside = np.ones(len(pts), dtype=bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        inside &= cross > 0  # strictly left of every edge
    return pts[~inside]


def convex_hull_2d(xy: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain. Returns CCW hull vertices (N, 2)."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) == 0:
        return pts.reshape(0, 2)
    pts = _drop_interior(pts)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    # Drop exact duplicates that break the chain.
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    pts = pts[keep]
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def minimum_area_rotation(xy: np.ndarray) -> np.ndarray:
    """Rotate points so their minimum-area bounding rectangle is axis aligned.

    Use the convex hull of a bounded sample for dense input. A cloud without
    enough points to define a direction keeps its original orientation.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 3:
        return np.eye(2)
    # Hull of a capped subsample is enough for orientation and much faster
    # on multi-million-point faces.
    work = xy
    if len(work) > _ORIENTATION_SAMPLE_POINTS:
        rng = np.random.default_rng(0)
        work = work[rng.choice(len(work), _ORIENTATION_SAMPLE_POINTS, replace=False)]
    hull = convex_hull_2d(work)
    if len(hull) < 2:
        return np.eye(2)

    best_area = np.inf
    best_rotation = np.eye(2)
    for i in range(len(hull)):
        edge = hull[(i + 1) % len(hull)] - hull[i]
        elen = float(np.linalg.norm(edge))
        if elen < 1e-12:
            continue
        cosine = edge[0] / elen
        sine = edge[1] / elen
        # Rotate by -atan2 so this hull edge lies on +u.
        rotation = np.array([[cosine, sine], [-sine, cosine]], dtype=np.float64)
        aligned = hull @ rotation.T
        area = float(
            (aligned[:, 0].max() - aligned[:, 0].min())
            * (aligned[:, 1].max() - aligned[:, 1].min())
        )
        if area < best_area:
            best_area = area
            best_rotation = rotation
    return best_rotation
