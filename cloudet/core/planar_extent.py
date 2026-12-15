"""Convex outlines and oriented bounding rectangles of planar points."""

import numpy as np


# Below this size, scanning the full set is cheaper than filtering its interior.
_INTERIOR_FILTER_MIN_POINTS = 64

# Bound the hull used to orient a dense set without changing the full extent.
_ORIENTATION_SAMPLE_POINTS = 80_000


def _drop_interior(points: np.ndarray) -> np.ndarray:
    """Points not strictly inside the polygon of the 8 extreme points (Akl–Toussaint).

    A point strictly inside a polygon whose corners are points of the set is
    never a hull vertex, so the hull of what is left is the same; the Python
    loop of the monotone chain then runs on a few hundred points, not 80k.
    """
    if len(points) < _INTERIOR_FILTER_MIN_POINTS:
        return points
    x, y = points[:, 0], points[:, 1]
    keys = (x, y, x + y, x - y)
    corners = []
    for projection in keys:
        corners.append(int(np.argmin(projection)))
        corners.append(int(np.argmax(projection)))
    polygon = points[np.unique(corners)]
    center = polygon.mean(axis=0)
    angles = np.arctan2(polygon[:, 1] - center[1], polygon[:, 0] - center[0])
    polygon = polygon[np.argsort(angles)]  # counter-clockwise
    if len(polygon) < 3:
        return points
    inside = np.ones(len(points), dtype=bool)
    for i in range(len(polygon)):
        start, end = polygon[i], polygon[(i + 1) % len(polygon)]
        cross = (end[0] - start[0]) * (y - start[1]) - (end[1] - start[1]) * (x - start[0])
        inside &= cross > 0  # strictly left of every edge
    return points[~inside]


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

    lower = _hull_chain(pts)
    upper = _hull_chain(pts[::-1])
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _hull_chain(points):
    """Build one half of the hull from points ordered along its traversal."""
    def cross(origin, first, second):
        return ((first[0] - origin[0]) * (second[1] - origin[1])
                - (first[1] - origin[1]) * (second[0] - origin[0]))

    chain = []
    for point in points:
        while len(chain) >= 2 and cross(chain[-2], chain[-1], point) <= 0:
            chain.pop()
        chain.append(point)
    return chain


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
        length = float(np.linalg.norm(edge))
        if length < 1e-12:
            continue
        cosine = edge[0] / length
        sine = edge[1] / length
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
