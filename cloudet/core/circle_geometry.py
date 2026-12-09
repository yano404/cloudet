"""Geometric constructions for circles."""

import numpy as np


def circle_from_three_points(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Circumcircle of three non-collinear points.

    Returns ``(center, unit_normal, radius)`` or ``None`` if degenerate.
    """
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    c = np.asarray(c, dtype=np.float64).reshape(3)
    ab = b - a
    ac = c - a
    normal = np.cross(ab, ac)
    nlen = np.linalg.norm(normal)
    if not np.isfinite(nlen) or nlen < 1e-12:
        return None
    normal = normal / nlen
    # Circumcenter in plane: solve linear system in ab/ac basis.
    # Using the formula: perpendicular bisector intersection.
    ab2 = float(ab @ ab)
    ac2 = float(ac @ ac)
    abac = float(ab @ ac)
    denom = ab2 * ac2 - abac * abac
    if abs(denom) < 1e-18:
        return None
    # Center = a + α ab + β ac
    alpha = 0.5 * (ac2 * (ab2 - abac)) / denom
    beta = 0.5 * (ab2 * (ac2 - abac)) / denom
    center = a + alpha * ab + beta * ac
    radius = float(np.linalg.norm(center - a))
    if not np.isfinite(radius) or radius <= 0.0:
        return None
    return center, normal, radius
