"""Separate points into levels using distances normal to a plane."""

from itertools import chain, combinations

import numpy as np

from cloudet.core.constants import STEP_GAP_MM, STEP_PLANE_MM
from cloudet.core.plane_geometry import fit_plane_lsq


def height_reference_plane(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the least-squares plane normal and center used to measure step heights."""
    return fit_plane_lsq(P, compute_backend="numpy").normal, P.mean(axis=0)


def _levels(h: np.ndarray, gap_mm: float) -> list[np.ndarray]:
    order = np.argsort(h)
    return np.split(order, np.flatnonzero(np.diff(h[order]) > gap_mm) + 1)


def split_by_height(P: np.ndarray, gap_mm: float = STEP_GAP_MM, level_mm: float = STEP_PLANE_MM) -> list[np.ndarray]:
    """The stickers (points P) as faces: one when they lie within ``gap_mm`` / 2 of their plane; otherwise
    the normal (of their plane or of a plane through three of them) along which their heights fall into the
    fewest levels — neighbours more than ``gap_mm`` apart, each level within ``level_mm`` — and the levels.
    (Their own plane alone is tilted by a step whose levels sit on different sides.) Returns index arrays."""
    indices = np.arange(len(P))
    if len(P) < 4:
        return [indices]
    try:
        normal, centre = height_reference_plane(P)
    except ValueError:
        return [indices]
    residuals = (P - centre) @ normal
    if np.abs(residuals).max() <= gap_mm / 2:
        return [indices]
    best = None
    for triangle in chain((None,), combinations(range(len(P)), 3)):
        if triangle is None:
            candidate_normal = normal
        else:
            first, second, third = triangle
            cross = np.cross(P[second] - P[first], P[third] - P[first])
            cross_norm = np.linalg.norm(cross)
            if cross_norm < 1e-9:
                continue
            candidate_normal = cross / cross_norm
        heights = P @ candidate_normal
        levels = _levels(heights, gap_mm)
        if any(np.ptp(heights[level]) > level_mm for level in levels):
            continue
        spread = float(sum(np.var(heights[level]) * len(level) for level in levels))
        key = (len(levels), spread)
        if best is None or key < best[0]:
            best = (key, levels)
    if best is None:  # no normal gives tidy levels: one face (its fit says how far the stickers scatter)
        return [indices]
    return sorted((np.sort(level) for level in best[1]), key=lambda level: int(level[0]))
