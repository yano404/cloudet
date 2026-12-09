"""Cylinder geometry."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _sample_indices(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    size = int(min(size, n))
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    if size >= n:
        return np.arange(n, dtype=np.int64)
    return rng.choice(n, size=size, replace=False).astype(np.int64, copy=False)


def distances_to_axis(
    points: np.ndarray,
    axis_point: np.ndarray,
    axis_dir: np.ndarray,
) -> np.ndarray:
    """Perpendicular distance from each point to the infinite axis.

    Uses ``sqrt(|w|^2 - (w·u)^2)`` instead of ``np.cross`` to avoid a
    temporary ``(N, 3)`` allocation (important for large RANSAC clouds).
    """
    pts = np.asarray(points, dtype=np.float64, order="C")
    p = np.asarray(axis_point, dtype=np.float64).reshape(3)
    u = np.asarray(axis_dir, dtype=np.float64).reshape(3)
    nu = np.linalg.norm(u)
    if not np.isfinite(nu) or nu == 0.0:
        raise ValueError("axis direction must be finite and non-zero")
    u = u / nu
    w = pts - p
    # |w × u|^2 = |w|^2 |u|^2 - (w·u)^2 with |u|=1
    w2 = np.einsum("ij,ij->i", w, w)
    wu = w @ u
    return np.sqrt(np.maximum(w2 - wu * wu, 0.0))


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


def cylinder_from_three_points(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
) -> Cylinder | None:
    """Build a cylinder seed from three surface points (circumcircle axis).

    The three points should lie near one cross-section of the cylinder (not
    collinear). When ``diameter_fixed`` is true, the circumcircle supplies
    axis + center and ``diameter_mm`` locks Φ.
    """
    circ = circle_from_three_points(a, b, c)
    if circ is None:
        return None
    center, normal, radius = circ
    fixed = bool(diameter_fixed)
    if fixed:
        if diameter_mm is None or float(diameter_mm) <= 0:
            raise ValueError("diameter_fixed requires diameter_mm > 0")
        diam = float(diameter_mm)
    else:
        diam = float(diameter_mm) if diameter_mm is not None else 2.0 * radius
    if not np.isfinite(diam) or diam <= 0.0:
        return None
    return Cylinder(
        point=center,
        direction=normal,
        diameter_mm=diam,
        diameter_fixed=fixed,
    )


@dataclass(frozen=True)
class Cylinder:
    """Infinite cylinder: point on axis, unit direction, diameter (mm)."""

    point: np.ndarray  # (3,)
    direction: np.ndarray  # (3,) unit
    diameter_mm: float
    diameter_fixed: bool = False

    def __post_init__(self):
        p = np.asarray(self.point, dtype=np.float64).reshape(3)
        u = np.asarray(self.direction, dtype=np.float64).reshape(3)
        nu = np.linalg.norm(u)
        if not np.isfinite(nu) or nu == 0.0:
            raise ValueError("cylinder direction must be finite and non-zero")
        u = u / nu
        # Sign: largest-magnitude component of direction is non-negative.
        k = int(np.argmax(np.abs(u)))
        if u[k] < 0:
            u = -u
        diam = float(self.diameter_mm)
        if not np.isfinite(diam) or diam <= 0.0:
            raise ValueError("diameter_mm must be finite and > 0")
        object.__setattr__(self, "point", p)
        object.__setattr__(self, "direction", u)
        object.__setattr__(self, "diameter_mm", diam)
        object.__setattr__(self, "diameter_fixed", bool(self.diameter_fixed))

    @property
    def radius_mm(self) -> float:
        return 0.5 * self.diameter_mm

    def radial_distances(self, points: np.ndarray) -> np.ndarray:
        return distances_to_axis(points, self.point, self.direction)

    def residuals(self, points: np.ndarray) -> np.ndarray:
        """Signed radial residual: dist_to_axis − radius."""
        return self.radial_distances(points) - self.radius_mm

    def distances(self, points: np.ndarray) -> np.ndarray:
        return np.abs(self.residuals(points))


@dataclass
class CylinderFitResult:
    cylinder: Cylinder
    inlier_mask: np.ndarray
    n_iterations: int
    converged: bool
    threshold: float
    stats_inliers: dict
    stats_all: dict
    status: str = "ok"
    reasons: list[str] | None = None

    def __post_init__(self):
        if self.reasons is None:
            self.reasons = []

    @property
    def n_inliers(self) -> int:
        return int(np.count_nonzero(self.inlier_mask))
