"""Count the points that could correspond over a shared grid of cubes."""

import numpy as np
from scipy.spatial import cKDTree


def estimate_overlap(source: np.ndarray, target: np.ndarray, radius_mm: float) -> int:
    """Return the smaller of the two point counts in shared or adjacent cubes."""
    if not len(source) or not len(target):
        return 0
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("overlap distance must be finite and positive")
    source_low, source_high = source.min(axis=0), source.max(axis=0)
    target_low, target_high = target.min(axis=0), target.max(axis=0)
    if np.any(np.maximum(source_low, target_low) - np.minimum(source_high, target_high) > radius_mm):
        return 0
    origin = np.minimum(source_low, target_low)
    source_cells, source_counts = _occupied_cubes(source, target_low, target_high, origin, radius_mm)
    target_cells, target_counts = _occupied_cubes(target, source_low, source_high, origin, radius_mm)
    return min(_count_near_cubes(source_cells, source_counts, target_cells),
               _count_near_cubes(target_cells, target_counts, source_cells))


def _occupied_cubes(points, other_low, other_high, origin, cell_size):
    inside = np.all((points >= other_low - cell_size) & (points <= other_high + cell_size), axis=1)
    cells = np.floor((points[inside] - origin) / cell_size)
    return np.unique(cells, axis=0, return_counts=True)


def _count_near_cubes(cells, counts, other_cells):
    if not len(other_cells) or not len(cells):
        return 0
    # In integer cube coordinates a Chebyshev distance of one includes every touching cube.
    distance, _ = cKDTree(other_cells).query(cells, p=np.inf, distance_upper_bound=np.nextafter(1., 2.))
    return int(counts[np.isfinite(distance)].sum())
