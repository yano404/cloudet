"""Cylinder refinement."""

from __future__ import annotations

import numpy as np
from cloudet.core.cylinder_geometry import (Cylinder, distances_to_axis)


def refine_cylinder(
    points: np.ndarray,
    init: Cylinder,
    *,
    max_iterations: int = 10,
    diameter_mm: float | None = None,
    diameter_fixed: bool | None = None,
    update_direction: bool = True,
) -> Cylinder:
    """Refine axis point and diameter; optionally refresh direction via PCA.

    Cross-section center comes from an algebraic 2D circle fit in the plane
    perpendicular to the current direction. Diameter uses that fit (or the
    median radial distance) unless fixed. When ``update_direction`` is true,
    each iteration also re-estimates the axis from the inlier covariance
    (largest-variance eigenvector), which helps after a good RANSAC seed.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(pts) < 3:
        raise ValueError("need at least 3 points")

    fixed = init.diameter_fixed if diameter_fixed is None else bool(diameter_fixed)
    diam = float(init.diameter_mm if diameter_mm is None else diameter_mm)
    u = np.asarray(init.direction, dtype=np.float64).reshape(3)
    u = u / np.linalg.norm(u)
    p = np.asarray(init.point, dtype=np.float64).reshape(3).copy()

    for _ in range(int(max_iterations)):
        if update_direction and len(pts) >= 3:
            centered0 = pts - pts.mean(axis=0)
            cov = centered0.T @ centered0
            evals, evecs = np.linalg.eigh(cov)
            u_new = evecs[:, int(np.argmax(evals))]
            u_new = u_new / np.linalg.norm(u_new)
            if float(u_new @ u) < 0.0:
                u_new = -u_new
            u = u_new

        tmp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(u, tmp)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)

        centroid = pts.mean(axis=0)
        centered = pts - centroid
        xy = np.column_stack([centered @ e1, centered @ e2])
        x = xy[:, 0]
        y = xy[:, 1]
        A = np.column_stack([x, y, np.ones(len(xy))])
        bvec = -(x * x + y * y)
        try:
            sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
            d_coe, e_coe, f_coe = sol
            cx = -0.5 * d_coe
            cy = -0.5 * e_coe
            r2 = cx * cx + cy * cy - f_coe
            if np.isfinite(r2) and r2 > 0:
                c_xy = np.array([cx, cy], dtype=np.float64)
                if not fixed:
                    diam = 2.0 * float(np.sqrt(r2))
            else:
                c_xy = xy.mean(axis=0)
        except np.linalg.LinAlgError:
            c_xy = xy.mean(axis=0)
        p = centroid + c_xy[0] * e1 + c_xy[1] * e2
        if not fixed:
            med = float(np.median(distances_to_axis(pts, p, u)))
            if med > 0.0 and np.isfinite(med):
                diam = 0.5 * (diam + 2.0 * med)

    return Cylinder(point=p, direction=u, diameter_mm=diam, diameter_fixed=fixed)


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

    Unlike :func:`refine_cylinder` (algebraic 2D circle), this directly
    minimizes geometric distance to the cylinder surface. Better on short
    arcs / partial ducts. With ``lock_direction``, only the axis point (and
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

    # State: unit direction u, axis point p (near centroid), radius r.
    n = len(pts)
    lam = float(damping)
    eps = 1e-7

    def pack() -> np.ndarray:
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

    def apply(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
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

    def residual_vec(x: np.ndarray) -> np.ndarray:
        pp, uu, rr = apply(x)
        return distances_to_axis(pts, pp, uu) - rr

    x = pack()
    prev_cost = float(np.dot(residual_vec(x), residual_vec(x)))

    for _ in range(int(max_iterations)):
        res = residual_vec(x)
        pdim = len(x)
        J = np.empty((n, pdim), dtype=np.float64)
        for j in range(pdim):
            x2 = x.copy()
            step = eps * max(1.0, abs(float(x[j])))
            x2[j] += step
            J[:, j] = (residual_vec(x2) - res) / step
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
            p, u, r = apply(x_trial)
            prev_cost = cost
            lam = max(lam * 0.4, 1e-8)
            x = pack()  # reabsorb direction into u; reset d1,d2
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
