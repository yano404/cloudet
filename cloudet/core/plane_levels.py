"""Separate points into levels using distances normal to a plane."""

from itertools import combinations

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
    idx = np.arange(len(P))
    if len(P) < 4:
        return [idx]
    try:
        n, c = height_reference_plane(P)
    except ValueError:
        return [idx]
    r = (P - c) @ n
    if np.abs(r).max() <= gap_mm / 2:
        return [idx]
    best = None
    for tri in [None, *combinations(range(len(P)), 3)]:
        if tri is None:
            m = n
        else:
            m = np.cross(P[tri[1]] - P[tri[0]], P[tri[2]] - P[tri[0]])
            if np.linalg.norm(m) < 1e-9:
                continue
            m = m / np.linalg.norm(m)
        h = P @ m
        levels = _levels(h, gap_mm)
        if any(np.ptp(h[lv]) > level_mm for lv in levels) or len(levels) < 1:
            continue
        spread = float(sum(np.var(h[lv]) * len(lv) for lv in levels))
        key = (len(levels), spread)
        if best is None or key < best[0]:
            best = (key, levels)
    if best is None:  # no normal gives tidy levels: one face (its fit says how far the stickers scatter)
        return [idx]
    return sorted((np.sort(lv) for lv in best[1]), key=lambda lv: int(lv[0]))  # in the stickers' order
