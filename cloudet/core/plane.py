"""High-precision plane fitting core.

Plane model: n . x + d = 0 with |n| = 1 (Hesse normal form).
All distances are signed distances along the unit normal, in the same
unit as the input coordinates (millimetres for FARO exports).

Design notes
------------
* RANSAC is used only to select points (outlier rejection); the final
  plane always comes from an orthogonal least-squares fit that is fully
  under our control (see ``robust_fit_plane``).
* Statistics are reported both for the inlier set (truncated
  distribution -- underestimates the true noise) and for the full input
  set, plus a truncation-robust sigma estimate (``mad_sigma``).
* All randomness is controlled by an explicit seed for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.array_backend import ArrayContext, DevicePoints, get_context

__all__ = [
    "Plane",
    "FitResult",
    "fit_plane_lsq",
    "ransac_plane",
    "ransac_plane_open3d",
    "run_ransac",
    "robust_fit_plane",
    "residual_stats",
    "mad_sigma",
    "RANSAC_BACKENDS",
    "normalize_ransac_backend",
]


from cloudet.core.plane_geometry import (
    Plane,
    fit_plane_lsq,
    fit_plane_lsq_device,
    mad_sigma,
    residual_stats,
)
from cloudet.core.plane_ransac import (
    RANSAC_BACKENDS,
    _sample_indices,
    normalize_ransac_backend,
    ransac_plane,
    ransac_plane_open3d,
    run_ransac,
)

_LSQ_MAX_POINTS = 300_000
_MAD_MAX_SAMPLES = 100_000


# Plane model


# Statistics


# Fitting


@dataclass
class FitResult:
    plane: Plane
    inlier_mask: np.ndarray  # bool, shape (N,) on the input points
    n_iterations: int
    converged: bool
    threshold: float
    stats_inliers: dict  # truncated statistics (inliers only)
    stats_all: dict  # untruncated statistics (all input points)

    @property
    def n_inliers(self) -> int:
        return int(np.count_nonzero(self.inlier_mask))


def robust_fit_plane(
    points: np.ndarray,
    threshold: float | None = None,
    sigma_factor: float = 3.0,
    max_iterations: int = 50,
    init: Plane | None = None,
    min_inlier_fraction: float = 0.1,
    *,
    compute_backend: str = "auto",
    device_points: DevicePoints | None = None,
    fit_mask: np.ndarray | None = None,
    max_fit_points: int | None = _LSQ_MAX_POINTS,
    seed: int = 0,
) -> FitResult:
    """Iterative reweighted plane fit: LSQ -> reselect -> refit.

    Starting from ``init`` (or an LSQ fit of all points), points within
    the threshold are selected and refit until the inlier set is stable.
    If ``threshold`` is None it is chosen adaptively per iteration as
    ``sigma_factor * mad_sigma`` of the current residuals, which is
    robust against truncation bias.

    When the masked (or full) input exceeds ``max_fit_points``, the
    iterative refit runs on a seeded subsample and applies the final
    threshold once on the full input for the returned inlier mask.
    """
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    if n < 3:
        raise ValueError("need at least 3 points")
    if fit_mask is not None:
        fit_mask = np.asarray(fit_mask, dtype=bool)
        if fit_mask.shape != (n,):
            raise ValueError("fit_mask must have shape (N,)")
        if np.count_nonzero(fit_mask) < 3:
            raise ValueError("need at least 3 points in fit_mask")

    if device_points is not None:
        ctx = device_points.ctx
        if ctx.name == "numpy":
            return _robust_fit_plane_cpu(
                points,
                threshold,
                sigma_factor,
                max_iterations,
                init,
                min_inlier_fraction,
                fit_mask=fit_mask,
                max_fit_points=max_fit_points,
                seed=seed,
            )
        return _robust_fit_plane_cupy(
            points,
            threshold,
            sigma_factor,
            max_iterations,
            init,
            min_inlier_fraction,
            ctx,
            pts_dev=device_points.pts,
            fit_mask=fit_mask,
            max_fit_points=max_fit_points,
            seed=seed,
        )

    ctx = get_context(compute_backend, n_points=n)
    if ctx.name == "numpy":
        return _robust_fit_plane_cpu(
            points,
            threshold,
            sigma_factor,
            max_iterations,
            init,
            min_inlier_fraction,
            fit_mask=fit_mask,
            max_fit_points=max_fit_points,
            seed=seed,
        )
    return _robust_fit_plane_cupy(
        points,
        threshold,
        sigma_factor,
        max_iterations,
        init,
        min_inlier_fraction,
        ctx,
        fit_mask=fit_mask,
        max_fit_points=max_fit_points,
        seed=seed,
    )


def _robust_fit_iterate_cpu(
    host: np.ndarray,
    *,
    threshold: float | None,
    sigma_factor: float,
    max_iterations: int,
    init: Plane | None,
    min_inlier_fraction: float,
    seed: int,
    lsq_max_points: int | None,
) -> tuple[Plane, float, bool, int]:
    n_fit = len(host)
    plane = init if init is not None else fit_plane_lsq(host, compute_backend="numpy")
    r = plane.signed_distances(host)
    mask = np.ones(n_fit, dtype=bool)
    rng = np.random.default_rng(int(seed))
    converged = False
    thr = threshold if threshold is not None else float("nan")

    for it in range(1, max_iterations + 1):
        if threshold is None:
            thr = sigma_factor * mad_sigma(
                r[mask], max_samples=_MAD_MAX_SAMPLES, seed=seed
            )
            if not np.isfinite(thr) or thr <= 0:
                raise ValueError("adaptive threshold collapsed (degenerate residuals)")
        new_mask = np.abs(r) <= thr
        if np.count_nonzero(new_mask) < max(3, int(min_inlier_fraction * n_fit)):
            raise ValueError(
                f"too few inliers ({int(np.count_nonzero(new_mask))}) "
                f"at threshold {thr:.6g}"
            )
        if np.array_equal(new_mask, mask) and it > 1:
            converged = True
            break
        mask = new_mask
        in_idx = np.flatnonzero(mask)
        if lsq_max_points is not None and len(in_idx) > lsq_max_points:
            in_idx = in_idx[_sample_indices(len(in_idx), lsq_max_points, rng)]
        plane = fit_plane_lsq(host[in_idx], compute_backend="numpy")
        r = plane.signed_distances(host)
    return plane, float(thr), converged, it


def _robust_fit_plane_cpu(
    points: np.ndarray,
    threshold: float | None,
    sigma_factor: float,
    max_iterations: int,
    init: Plane | None,
    min_inlier_fraction: float,
    fit_mask: np.ndarray | None = None,
    max_fit_points: int | None = _LSQ_MAX_POINTS,
    seed: int = 0,
) -> FitResult:
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    if fit_mask is not None:
        fit_idx = np.flatnonzero(np.asarray(fit_mask, dtype=bool))
        host = points[fit_idx]
        n_fit = len(host)
    else:
        fit_idx = None
        host = points
        n_fit = n

    work = host
    if max_fit_points is not None and n_fit > int(max_fit_points):
        rng = np.random.default_rng(int(seed))
        work = host[_sample_indices(n_fit, int(max_fit_points), rng)]

    plane, thr, converged, it = _robust_fit_iterate_cpu(
        work,
        threshold=threshold,
        sigma_factor=sigma_factor,
        max_iterations=max_iterations,
        init=init,
        min_inlier_fraction=min_inlier_fraction,
        seed=seed,
        lsq_max_points=max_fit_points,
    )

    eval_r = plane.signed_distances(points)
    inlier = np.abs(eval_r) <= thr
    if fit_mask is not None:
        inlier &= np.asarray(fit_mask, dtype=bool)
        stats_all = residual_stats(eval_r[fit_mask])
    else:
        stats_all = residual_stats(eval_r)
    return FitResult(
        plane=plane,
        inlier_mask=inlier,
        n_iterations=it,
        converged=converged,
        threshold=float(thr),
        stats_inliers=residual_stats(eval_r[inlier]),
        stats_all=stats_all,
    )


def _robust_fit_iterate_cupy(
    work_pts,
    ctx: ArrayContext,
    *,
    threshold: float | None,
    sigma_factor: float,
    max_iterations: int,
    init: Plane | None,
    min_inlier_fraction: float,
    seed: int,
    lsq_max_points: int | None,
) -> tuple[Plane, float, bool, int]:
    xp = ctx.xp
    n_fit = int(work_pts.shape[0])
    if init is not None:
        plane = init
    else:
        plane = fit_plane_lsq_device(work_pts, ctx)
    normal = ctx.to_device(plane.normal)
    d = float(plane.d)
    mask = xp.ones(n_fit, dtype=bool)
    rng = np.random.default_rng(int(seed))
    converged = False
    thr = threshold if threshold is not None else float("nan")
    r = work_pts @ normal + d

    for it in range(1, max_iterations + 1):
        if threshold is None:
            thr = sigma_factor * mad_sigma(r[mask], max_samples=_MAD_MAX_SAMPLES, seed=seed, ctx=ctx)
            if not np.isfinite(thr) or thr <= 0:
                raise ValueError("adaptive threshold collapsed (degenerate residuals)")
        new_mask = xp.abs(r) <= thr
        n_in = int(xp.count_nonzero(new_mask).item())
        if n_in < max(3, int(min_inlier_fraction * n_fit)):
            raise ValueError(
                f"too few inliers ({n_in}) at threshold {thr:.6g}"
            )
        if xp.array_equal(new_mask, mask) and it > 1:
            converged = True
            break
        mask = new_mask
        n_lsq = int(xp.count_nonzero(mask).item())
        if lsq_max_points is not None and n_lsq > int(lsq_max_points):
            idx = xp.flatnonzero(mask)
            sel = xp.asarray(
                _sample_indices(n_lsq, int(lsq_max_points), rng), dtype=xp.int64
            )
            plane = fit_plane_lsq_device(work_pts[idx[sel]], ctx)
        else:
            plane = fit_plane_lsq_device(work_pts, ctx, mask=mask)
        normal = ctx.to_device(plane.normal)
        d = float(plane.d)
        r = work_pts @ normal + d
    return plane, float(thr), converged, it


def _robust_fit_plane_cupy(
    points: np.ndarray,
    threshold: float | None,
    sigma_factor: float,
    max_iterations: int,
    init: Plane | None,
    min_inlier_fraction: float,
    ctx: ArrayContext,
    *,
    pts_dev=None,
    fit_mask: np.ndarray | None = None,
    max_fit_points: int | None = _LSQ_MAX_POINTS,
    seed: int = 0,
) -> FitResult:
    xp = ctx.xp
    n = len(points)
    pts = pts_dev if pts_dev is not None else ctx.to_device(points)
    fit_mask_g = ctx.to_device_bool(fit_mask) if fit_mask is not None else None
    n_fit = int(xp.count_nonzero(fit_mask_g).item()) if fit_mask_g is not None else n

    if fit_mask_g is not None:
        fit_idx = xp.flatnonzero(fit_mask_g)
    else:
        fit_idx = None

    if max_fit_points is not None and n_fit > int(max_fit_points):
        rng = np.random.default_rng(int(seed))
        if fit_idx is not None:
            sel = xp.asarray(
                _sample_indices(n_fit, int(max_fit_points), rng), dtype=xp.int64
            )
            work_pts = pts[fit_idx[sel]]
        else:
            sel = xp.asarray(
                _sample_indices(n, int(max_fit_points), rng), dtype=xp.int64
            )
            work_pts = pts[sel]
    elif fit_idx is not None:
        work_pts = pts[fit_idx]
    else:
        work_pts = pts

    plane, thr, converged, it = _robust_fit_iterate_cupy(
        work_pts,
        ctx,
        threshold=threshold,
        sigma_factor=sigma_factor,
        max_iterations=max_iterations,
        init=init,
        min_inlier_fraction=min_inlier_fraction,
        seed=seed,
        lsq_max_points=max_fit_points,
    )

    normal = ctx.to_device(plane.normal)
    r = pts @ normal + plane.d
    inlier = xp.abs(r) <= thr
    if fit_mask_g is not None:
        inlier = inlier & fit_mask_g
    inlier_np = ctx.asbool(inlier)
    r_np = ctx.asnumpy(r)
    if fit_mask is not None:
        fit_mask_np = np.asarray(fit_mask, dtype=bool)
        stats_all = residual_stats(r_np[fit_mask_np])
    else:
        stats_all = residual_stats(r_np)
    return FitResult(
        plane=plane,
        inlier_mask=inlier_np,
        n_iterations=it,
        converged=converged,
        threshold=float(thr),
        stats_inliers=residual_stats(r_np[inlier_np]),
        stats_all=stats_all,
    )
