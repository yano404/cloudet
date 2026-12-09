"""Infinite cylinder fitting (RANSAC + iterative refine).

Cylinder model: axis point ``p``, unit direction ``u``, diameter ``Φ`` (mm).
Radial residual for a point ``x`` is ``| |(x-p)×u| − Φ/2 |``.

API and on-disk fields use **diameter_mm** (Φ). Internally radius is ``Φ/2``.
When ``diameter_fixed`` is true, only the axis is estimated.
"""

from __future__ import annotations


import numpy as np

from cloudet.core.plane import mad_sigma, residual_stats

__all__ = [
    "Cylinder",
    "CylinderFitResult",
    "circle_from_three_points",
    "cylinder_from_three_points",
    "distances_to_axis",
    "ransac_cylinder",
    "refine_cylinder",
    "refine_cylinder_geometric",
    "robust_fit_cylinder",
]

# RANSAC inlier boot when ``threshold`` is None (adaptive refine afterward).

from cloudet.core.cylinder_geometry import (
    Cylinder,
    CylinderFitResult,
    _sample_indices,
    circle_from_three_points,
    cylinder_from_three_points,
    distances_to_axis,
)
from cloudet.core.cylinder_refinement import refine_cylinder, refine_cylinder_geometric

CYLINDER_DEFAULT_RANSAC_MM = 3.0
# Cap points used while scoring RANSAC hypotheses (full cloud scored once at end).
CYLINDER_RANSAC_MAX_SCORE_POINTS = 80_000
# Cap points kept in the cylinder seed ball before shell filtering.
CYLINDER_PICK_MAX_BALL_POINTS = 400_000


def ransac_cylinder(
    points: np.ndarray,
    threshold: float,
    n_iterations: int = 1000,
    seed: int = 0,
    *,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
    diameter_tol_mm: float | None = None,
    min_diameter_mm: float = 1e-3,
    max_diameter_mm: float | None = None,
    max_score_points: int = CYLINDER_RANSAC_MAX_SCORE_POINTS,
) -> tuple[Cylinder, np.ndarray]:
    """RANSAC cylinder with **per-iteration axis sampling**.

    Each hypothesis takes three points, builds their circumcircle, and uses
    that circle's plane normal as the cylinder axis (same geometric idea as
    pyransac3d; reimplemented in-house). This avoids locking the axis to a
    single PCA of a contaminated seed ball.

    With ``diameter_fixed``, only hypotheses whose circum-diameter is near
    ``diameter_mm`` are kept (axis + center estimated).

    Hypotheses are scored on a random subsample (``max_score_points``) to
    bound memory/time; the winning model is then evaluated on all points.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    if diameter_fixed and (diameter_mm is None or float(diameter_mm) <= 0):
        raise ValueError("diameter_fixed requires diameter_mm > 0")

    thresh = float(threshold)
    fixed = bool(diameter_fixed)
    fixed_diam = None if diameter_mm is None else float(diameter_mm)
    diam_tol = float(2.0 * thresh if diameter_tol_mm is None else diameter_tol_mm)
    min_d = float(min_diameter_mm)
    max_d = None if max_diameter_mm is None else float(max_diameter_mm)

    rng = np.random.default_rng(int(seed))
    n_all = len(pts)
    max_score = max(3, int(max_score_points))
    if n_all > max_score:
        score_idx = rng.choice(n_all, size=max_score, replace=False).astype(
            np.int64, copy=False
        )
        score_pts = pts[score_idx]
    else:
        score_idx = None
        score_pts = pts

    # PCA fallback axis (used only if no 3-point hypothesis succeeds).
    centroid = score_pts.mean(axis=0)
    centered = score_pts - centroid
    cov = centered.T @ centered
    evals, evecs = np.linalg.eigh(cov)
    u_pca = evecs[:, int(np.argmax(evals))]
    u_pca = u_pca / np.linalg.norm(u_pca)

    best_count = -1
    best_cyl: Cylinder | None = None
    n_iter = max(1, int(n_iterations))
    # Sample hypotheses from the scoring pool (same pool used for counting).
    n_score = len(score_pts)

    for _ in range(n_iter):
        idx = _sample_indices(n_score, 3, rng)
        circ = circle_from_three_points(
            score_pts[idx[0]], score_pts[idx[1]], score_pts[idx[2]]
        )
        if circ is None:
            continue
        center, normal, radius = circ
        hyp_diam = 2.0 * radius
        if hyp_diam < min_d or (max_d is not None and hyp_diam > max_d):
            continue
        if fixed:
            assert fixed_diam is not None
            if abs(hyp_diam - fixed_diam) > diam_tol:
                continue
            diam = fixed_diam
        else:
            diam = hyp_diam
        # Inline residual count without building a Cylinder each time.
        radial = distances_to_axis(score_pts, center, normal)
        count = int(np.count_nonzero(np.abs(radial - 0.5 * diam) <= thresh))
        if count > best_count:
            best_count = count
            best_cyl = Cylinder(
                point=center,
                direction=normal,
                diameter_mm=diam,
                diameter_fixed=fixed,
            )

    if best_cyl is None:
        dists = distances_to_axis(score_pts, centroid, u_pca)
        diam = (
            float(fixed_diam)
            if fixed and fixed_diam is not None
            else float(2.0 * np.median(dists))
        )
        if not np.isfinite(diam) or diam <= 0:
            diam = max(min_d, 1.0)
        best_cyl = Cylinder(
            point=centroid,
            direction=u_pca,
            diameter_mm=diam,
            diameter_fixed=fixed,
        )

    # One full-cloud evaluation for the winner only.
    best_mask = best_cyl.distances(pts) <= thresh
    return best_cyl, best_mask


def robust_fit_cylinder(
    points: np.ndarray,
    threshold: float | None = None,
    sigma_factor: float = 3.0,
    max_iterations: int = 40,
    *,
    init: Cylinder | None = None,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
    ransac_iterations: int = 800,
    seed: int = 0,
    min_inlier_fraction: float = 0.05,
    max_refine_points: int = 200_000,
) -> CylinderFitResult:
    """RANSAC (optional) then iterative inlier refine for a cylinder.

    Pass ``diameter_mm`` with ``diameter_fixed=True`` to lock Φ (drawing
    diameter). Otherwise diameter is estimated from inliers.
    """
    pts = np.asarray(points, dtype=np.float64, order="C")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(pts) < 3:
        raise ValueError("need at least 3 points")

    fixed = bool(diameter_fixed)
    if fixed and (diameter_mm is None or float(diameter_mm) <= 0):
        raise ValueError("diameter_fixed requires diameter_mm > 0")

    reasons: list[str] = []
    status = "ok"
    rng = np.random.default_rng(int(seed))

    if init is None:
        # Bootstrap threshold for RANSAC if adaptive.
        boot_thresh = (
            float(CYLINDER_DEFAULT_RANSAC_MM)
            if threshold is None
            else float(threshold)
        )
        cyl0, mask0 = ransac_cylinder(
            pts,
            boot_thresh,
            n_iterations=ransac_iterations,
            seed=seed,
            diameter_mm=diameter_mm,
            diameter_fixed=fixed,
        )
        n_ransac = ransac_iterations
        # RANSAC axis is noisy; allow PCA / geometric direction updates.
        lock_direction = False
    else:
        cyl0 = Cylinder(
            point=init.point,
            direction=init.direction,
            diameter_mm=float(diameter_mm)
            if (fixed and diameter_mm is not None)
            else float(init.diameter_mm),
            diameter_fixed=fixed,
        )
        mask0 = np.ones(len(pts), dtype=bool)
        n_ransac = 0
        # 3-point / user seeds: keep the axis. PCA on a short rim ring
        # otherwise replaces the cylinder axis with an in-plane direction.
        lock_direction = True

    cyl = cyl0
    mask = mask0
    thresh = float(threshold) if threshold is not None else None
    converged = False
    max_ref = max(3, int(max_refine_points))

    for it in range(int(max_iterations)):
        # Refine on a generous pool so the cross-section is well sampled.
        if thresh is None:
            resid0 = cyl.residuals(pts)
            mad0 = mad_sigma(resid0, seed=seed + it)
            if not np.isfinite(mad0) or mad0 <= 0:
                mad0 = float(np.median(np.abs(resid0))) + 1e-9
            pool_thresh = float(max(sigma_factor * mad0, 1.0))
        else:
            pool_thresh = float(max(3.0 * thresh, thresh))
        pool_mask = cyl.distances(pts) <= pool_thresh
        if int(np.count_nonzero(pool_mask)) < 3:
            pool_mask = np.ones(len(pts), dtype=bool)
        if int(np.count_nonzero(pool_mask)) < 3:
            reasons.append("too_few_inliers")
            status = "fail"
            break
        pool_idx = np.flatnonzero(pool_mask)
        if len(pool_idx) > max_ref:
            pool_idx = rng.choice(pool_idx, size=max_ref, replace=False)
        cyl = refine_cylinder(
            pts[pool_idx],
            cyl,
            diameter_mm=diameter_mm if fixed else None,
            diameter_fixed=fixed,
            update_direction=not lock_direction,
        )
        # Geometric polish: minimize ρ − r (helps short arcs / partial ducts).
        try:
            cyl = refine_cylinder_geometric(
                pts[pool_idx],
                cyl,
                diameter_mm=diameter_mm if fixed else None,
                diameter_fixed=fixed,
                lock_direction=lock_direction,
                seed=seed + it,
            )
        except (ValueError, np.linalg.LinAlgError):
            pass
        resid = cyl.residuals(pts)
        if thresh is None:
            mad = mad_sigma(resid[pool_idx], seed=seed + it)
            if not np.isfinite(mad) or mad <= 0:
                mad = float(np.median(np.abs(resid[pool_idx]))) + 1e-9
            cur_thresh = float(sigma_factor * mad)
        else:
            cur_thresh = float(thresh)
        new_mask = np.abs(resid) <= cur_thresh
        if np.array_equal(new_mask, mask):
            converged = True
            mask = new_mask
            thresh = cur_thresh
            break
        mask = new_mask
        thresh = cur_thresh
    else:
        thresh = float(thresh if thresh is not None else 1.0)

    if thresh is None:
        thresh = 1.0

    frac = float(np.count_nonzero(mask)) / float(len(pts))
    if frac < float(min_inlier_fraction):
        reasons.append("low_inlier_fraction")
        status = "suspect" if status == "ok" else status

    resid_all = cyl.residuals(pts)
    resid_in = resid_all[mask] if np.any(mask) else resid_all[:0]
    return CylinderFitResult(
        cylinder=cyl,
        inlier_mask=mask,
        n_iterations=n_ransac + int(max_iterations),
        converged=converged,
        threshold=float(thresh),
        stats_inliers=residual_stats(resid_in),
        stats_all=residual_stats(resid_all),
        status=status,
        reasons=reasons,
    )
