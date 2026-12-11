"""Cylinder geometry and geometric least-squares fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Cylinder", "distances_to_axis", "refine_cylinder_geometric"]


def distances_to_axis(
    points: np.ndarray,
    axis_point: np.ndarray,
    axis_dir: np.ndarray,
) -> np.ndarray:
    """Perpendicular distance from each point to the infinite axis.

    Uses ``sqrt(|w|^2 - (w·u)^2)`` instead of ``np.cross`` to avoid a
    temporary ``(N, 3)`` allocation.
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


def _cylinder_tangents(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal pair perpendicular to unit direction ``u``."""
    tmp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return e1, e2


def refine_cylinder_geometric(
    points: np.ndarray,
    init: Cylinder,
    *,
    max_iterations: int = 25,
    diameter_mm: float | None = None,
    diameter_fixed: bool | None = None,
    lock_direction: bool = False,
    damping: float = 1e-3,
    max_points: int = 50_000,
    seed: int = 0,
) -> Cylinder:
    """Nonlinear least-squares refine minimizing radial residuals ``ρ − r``.

    With ``lock_direction``, only the axis point (and
    optionally diameter) move in the plane perpendicular to the seed axis.
    """
    pts_all = np.asarray(points, dtype=np.float64, order="C")
    if pts_all.ndim != 2 or pts_all.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(pts_all) < 3:
        raise ValueError("need at least 3 points")

    if len(pts_all) > int(max_points):
        rng = np.random.default_rng(int(seed))
        pts = pts_all[
            rng.choice(len(pts_all), size=int(max_points), replace=False)
        ]
    else:
        pts = pts_all

    fixed = init.diameter_fixed if diameter_fixed is None else bool(diameter_fixed)
    if fixed and diameter_mm is not None and float(diameter_mm) <= 0:
        raise ValueError("diameter_fixed requires diameter_mm > 0")
    diam0 = float(init.diameter_mm if diameter_mm is None else diameter_mm)
    u = np.asarray(init.direction, dtype=np.float64).reshape(3)
    u = u / np.linalg.norm(u)
    p = np.asarray(init.point, dtype=np.float64).reshape(3).copy()
    centroid = pts.mean(axis=0)
    p = p + float((centroid - p) @ u) * u
    r = max(0.5 * diam0, 1e-6)

    lam = float(damping)

    def residual_vec(parameters):
        axis_point, direction, radius = _decode_axis(parameters, u, r, centroid, lock_direction, fixed)
        return distances_to_axis(pts, axis_point, direction) - radius

    x = _pack_axis(u, p, r, centroid, lock_direction, fixed)
    prev_cost = float(np.dot(residual_vec(x), residual_vec(x)))

    for _ in range(int(max_iterations)):
        res = residual_vec(x)
        pdim = len(x)
        J = _axis_jacobian(x, res, residual_vec)
        JTJ = J.T @ J
        g = J.T @ res
        JTJ.flat[:: pdim + 1] += lam
        try:
            delta = -np.linalg.solve(JTJ, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(delta)) or float(np.linalg.norm(delta)) < 1e-10:
            break
        x_trial = x + delta
        if not lock_direction:
            x_trial[2] = float(np.clip(x_trial[2], -0.4, 0.4))
            x_trial[3] = float(np.clip(x_trial[3], -0.4, 0.4))
        if not fixed:
            x_trial[-1] = max(float(x_trial[-1]), 1e-6)
        cost = float(np.dot(residual_vec(x_trial), residual_vec(x_trial)))
        if cost < prev_cost * (1.0 - 1e-12):
            p, u, r = _decode_axis(x_trial, u, r, centroid, lock_direction, fixed)
            prev_cost = cost
            lam = max(lam * 0.4, 1e-8)
            x = _pack_axis(u, p, r, centroid, lock_direction, fixed)  # reabsorb direction into u; reset d1,d2
        else:
            lam = min(lam * 2.5, 1e6)
            if lam >= 1e5:
                break

    return Cylinder(
        point=p,
        direction=u,
        diameter_mm=(2.0 * r) if not fixed else diam0,
        diameter_fixed=fixed,
    )


def _pack_axis(u, p, r, centroid, lock_direction, fixed) -> np.ndarray:
    e1, e2 = _cylinder_tangents(u)
    a = float((p - centroid) @ e1)
    b = float((p - centroid) @ e2)
    if lock_direction:
        return (
            np.array([a, b], dtype=np.float64)
            if fixed
            else np.array([a, b, r], dtype=np.float64)
        )
    # Direction as small offsets in the current tangent frame (always ~0
    # after each successful step that reabsorbs into u).
    if fixed:
        return np.array([a, b, 0.0, 0.0], dtype=np.float64)
    return np.array([a, b, 0.0, 0.0, r], dtype=np.float64)


def _decode_axis(x, u, r, centroid, lock_direction, fixed) -> tuple[np.ndarray, np.ndarray, float]:
    e1, e2 = _cylinder_tangents(u)
    uu = u
    if not lock_direction:
        uu = u + float(x[2]) * e1 + float(x[3]) * e2
        nu = float(np.linalg.norm(uu))
        if nu < 1e-12:
            uu = u
        else:
            uu = uu / nu
        if float(uu @ u) < 0.0:
            uu = -uu
        e1, e2 = _cylinder_tangents(uu)
    pp = centroid + float(x[0]) * e1 + float(x[1]) * e2
    pp = pp + float((centroid - pp) @ uu) * uu
    rr = r if fixed else max(float(x[-1]), 1e-6)
    return pp, uu, rr


# Relative step for finite differences in the geometric fit.
_AXIS_DIFFERENCE_STEP = 1e-7


def _axis_jacobian(x, res, residual_vec):
    """Differentiate the radial residuals in the current tangent frame."""
    pdim = len(x)
    J = np.empty((len(res), pdim), dtype=np.float64)
    for j in range(pdim):
        x2 = x.copy()
        step = _AXIS_DIFFERENCE_STEP * max(1.0, abs(float(x[j])))
        x2[j] += step
        J[:, j] = (residual_vec(x2) - res) / step
    return J
