"""Distances from scan points to a query point, evaluated in bounded batches."""

import numpy as np


_DISTANCE_CHUNK = 262_144
_MIN_NORMAL = np.finfo(np.float64).tiny


def _point_batches(points, candidates):
    count = len(points) if candidates is None else len(candidates)
    for start in range(0, count, _DISTANCE_CHUNK):
        span = slice(start, start + _DISTANCE_CHUNK)
        rows = span if candidates is None else candidates[span]
        yield rows, points[rows]


def _squared_distances(points, centre, scale=None):
    delta = np.subtract(points[:, 0], centre[0], dtype=np.float64)
    if scale is not None:
        delta /= scale
    distances = np.square(delta, out=delta)
    for axis in (1, 2):
        delta = np.subtract(points[:, axis], centre[axis], dtype=np.float64)
        if scale is not None:
            delta /= scale
        distances += np.square(delta, out=delta)
    return distances


def nearest_point_index(points, centre, candidates=None) -> int:
    """Return the source index of the closest point, taking the first candidate on a tie."""
    centre = np.asarray(centre, dtype=np.float64)
    nearest = None
    best = (3, np.inf)
    for rows, batch in _point_batches(points, candidates):
        with np.errstate(over="ignore", invalid="ignore"):
            distances = _squared_distances(batch, centre)
        local = int(np.argmin(distances))
        if distances[local] == 0 and np.array_equal(batch[local], centre):
            return local + rows.start if isinstance(rows, slice) else int(rows[local])
        distance = (1, distances[local])
        if distances[local] < _MIN_NORMAL or np.isinf(distances[local]):
            # Use a norm only in the ranges where squaring can collapse distinct distances.
            overflowed = np.isinf(distances[local])
            if overflowed:
                deltas = np.asarray(batch, dtype=np.float64) * .25 - centre * .25
            else:
                deltas = np.subtract(batch, centre, dtype=np.float64)
            norms = np.hypot(np.hypot(deltas[:, 0], deltas[:, 1]), deltas[:, 2])
            local = int(np.argmin(norms))
            distance = (2 if overflowed else 0, norms[local])
        if distance < best:
            nearest = local + rows.start if isinstance(rows, slice) else int(rows[local])
            best = distance
            if distance[1] == 0:
                return nearest
    if nearest is None:
        raise ValueError("No point candidates were available.")
    return nearest


def points_within_radius(points, centre, radius: float, candidates=None) -> np.ndarray:
    """Return source indices within the inclusive radius, in candidate order."""
    centre = np.asarray(centre, dtype=np.float64)
    radius = float(radius)
    if radius < 0:
        return np.empty(0, dtype=np.int64)
    squared_radius = radius * radius
    scale = radius if radius > 0 and not _MIN_NORMAL <= squared_radius < np.inf else None
    if scale is not None:
        squared_radius = 1.0
    parts = []
    for rows, batch in _point_batches(points, candidates):
        with np.errstate(over="ignore", invalid="ignore"):
            if radius == 0:
                inside = np.all(batch == centre, axis=1)
            else:
                inside = _squared_distances(batch, centre, scale) <= squared_radius
        if inside.any():
            parts.append(np.flatnonzero(inside) + rows.start if isinstance(rows, slice) else rows[inside])
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
