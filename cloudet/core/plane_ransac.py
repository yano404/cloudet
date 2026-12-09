"""Plane ransac."""

from __future__ import annotations

import numpy as np
from cloudet.core.array_backend import ArrayContext, DevicePoints, cupy_available, get_context
from cloudet.core.plane_geometry import (Plane)


def _sample_indices(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample ``size`` distinct indices from ``0..n-1`` without huge ``choice(n, ...)``."""
    size = int(min(size, n))
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    if size >= n:
        return np.arange(n, dtype=np.int64)
    if size * 8 < n:
        buf = np.empty(0, dtype=np.int64)
        while len(buf) < size:
            need = size - len(buf)
            draw = rng.integers(0, n, size=max(need * 2, need + 1024), dtype=np.int64)
            buf = np.unique(np.concatenate([buf, draw]))
        rng.shuffle(buf)
        return buf[:size]
    return rng.choice(n, size=size, replace=False).astype(np.int64, copy=False)


def ransac_plane(
    points: np.ndarray,
    threshold: float,
    n_iterations: int = 1000,
    seed: int = 0,
    n_hypo_points: int | None = 100_000,
    *,
    return_inlier_mask: bool = True,
) -> tuple[Plane, np.ndarray]:
    """Pure-numpy plane RANSAC (selector only -- refit afterwards).

    Hypotheses are generated from 3-point samples drawn from a random
    subset of at most ``n_hypo_points`` points (cheap), but inliers are
    counted on the full input (exact). Returns the best hypothesis
    plane and the boolean inlier mask of the *full* input against it.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("need at least 3 points")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    rng = np.random.default_rng(seed)
    if n_hypo_points is not None and len(points) > n_hypo_points:
        hypo_idx = rng.choice(len(points), size=n_hypo_points, replace=False)
        hypo_pts = points[hypo_idx]
    else:
        hypo_pts = points

    # Vectorised hypothesis generation: (n_iterations, 3, 3)
    samples = hypo_pts[rng.integers(0, len(hypo_pts), size=(n_iterations, 3))]
    v1 = samples[:, 1] - samples[:, 0]
    v2 = samples[:, 2] - samples[:, 0]
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-12
    normals[valid] /= norms[valid, None]
    ds = -np.einsum("ij,ij->i", normals, samples[:, 0])

    # Score on a subset for speed, then exact mask for the winner.
    score_pts = hypo_pts
    best_i, best_count = -1, -1
    for i in np.flatnonzero(valid):
        cnt = int(np.count_nonzero(np.abs(score_pts @ normals[i] + ds[i]) <= threshold))
        if cnt > best_count:
            best_count, best_i = cnt, i
    if best_i < 0:
        raise ValueError("RANSAC failed: no valid hypothesis")

    plane = Plane(normals[best_i], float(ds[best_i]))
    if not return_inlier_mask:
        return plane, np.empty(0, dtype=bool)
    inlier_mask = plane.distances(points) <= threshold
    return plane, inlier_mask


def ransac_plane_cupy(
    points: np.ndarray,
    threshold: float,
    n_iterations: int,
    seed: int,
    n_hypo_points: int | None,
    ctx: ArrayContext,
    *,
    pts_dev=None,
    return_inlier_mask: bool = True,
) -> tuple[Plane, np.ndarray]:
    """GPU-batched inlier scoring for plane RANSAC (selector only)."""
    xp = ctx.xp
    points = np.asarray(points, dtype=np.float64)
    pts = pts_dev if pts_dev is not None else ctx.to_device(points)
    rng = np.random.default_rng(seed)
    n = len(points)
    if n_hypo_points is not None and n > n_hypo_points:
        hypo_idx = rng.choice(n, size=n_hypo_points, replace=False)
        hypo_pts = pts[hypo_idx]
        hypo_np = points[hypo_idx]
    else:
        hypo_pts = pts
        hypo_np = points

    samples = hypo_np[rng.integers(0, len(hypo_np), size=(n_iterations, 3))]
    v1 = samples[:, 1] - samples[:, 0]
    v2 = samples[:, 2] - samples[:, 0]
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-12
    if not np.any(valid):
        raise ValueError("RANSAC failed: no valid hypothesis")
    normals[valid] /= norms[valid, None]
    ds = -np.einsum("ij,ij->i", normals, samples[:, 0])

    valid_idx = np.flatnonzero(valid)
    normals_g = xp.asarray(normals[valid], dtype=xp.float64)
    ds_g = xp.asarray(ds[valid], dtype=xp.float64)
    dists = xp.abs(hypo_pts @ normals_g.T + ds_g)
    counts = (dists <= threshold).sum(axis=0)
    best_j = int(xp.argmax(counts).item())
    best_i = int(valid_idx[best_j])

    plane = Plane(normals[best_i], float(ds[best_i]))
    if not return_inlier_mask:
        return plane, np.empty(0, dtype=bool)
    n_g = xp.asarray(plane.normal, dtype=xp.float64)
    inlier_mask = xp.abs(pts @ n_g + plane.d) <= threshold
    return plane, ctx.asbool(inlier_mask)


def ransac_plane_open3d(
    points: np.ndarray,
    threshold: float,
    n_iterations: int = 1000,
    seed: int = 0,
) -> tuple[Plane, np.ndarray]:
    """Plane RANSAC via Open3D's ``segment_plane`` (selector only).

    Same interface as [`ransac_plane`][cloudet.core.plane.ransac_plane].
    Note that Open3D refits the returned plane on its inliers internally;
    here the plane is used only as a seed for
    [`robust_fit_plane`][cloudet.core.plane.robust_fit_plane], so both backends feed
    the identical final estimator. Requires open3d to be installed.
    """
    try:
        import open3d as o3d
    except ImportError as e:
        raise ImportError(
            "RANSAC backend 'open3d' requested but open3d is not installed "
            "(pip install open3d, or use backend='numpy')"
        ) from e

    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("need at least 3 points")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    try:
        o3d.utility.random.seed(int(seed))  # open3d >= 0.16
    except AttributeError:
        pass  # older open3d: not seedable, results not reproducible

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    model, inliers = pcd.segment_plane(
        distance_threshold=float(threshold),
        ransac_n=3,
        num_iterations=int(n_iterations),
    )
    plane = Plane.from_array(np.asarray(model, dtype=np.float64))
    mask = np.zeros(len(points), dtype=bool)
    mask[np.asarray(inliers, dtype=np.int64)] = True
    return plane, mask


RANSAC_BACKENDS = ("seeded", "seeded_cpu", "open3d")


def normalize_ransac_backend(backend: str | None) -> str:
    """Map UI / settings values to a canonical RANSAC backend name.

    Legacy ``numpy`` is treated as ``seeded`` (GPU preferred when available).
    """
    name = (backend or "seeded").lower()
    if name == "numpy":
        return "seeded"
    if name in RANSAC_BACKENDS:
        return name
    raise ValueError(
        f"unknown RANSAC backend {backend!r} (choose from {RANSAC_BACKENDS})"
    )


def run_ransac(
    points: np.ndarray,
    threshold: float,
    n_iterations: int = 1000,
    seed: int = 0,
    backend: str = "seeded",
    n_hypo_points: int | None = 100_000,
    *,
    compute_backend: str = "auto",
    device_points: DevicePoints | None = None,
    return_inlier_mask: bool = True,
) -> tuple[Plane, np.ndarray]:
    """Dispatch plane RANSAC to the selected backend.

    Both backends are selectors only; the final plane always comes from
    [`robust_fit_plane`][cloudet.core.plane.robust_fit_plane] (orthogonal
    least squares), so the backend choice affects only which points seed
    the refit.

    ``seeded`` prefers GPU scoring when CuPy is available (independent of
    the caller's ``compute_backend`` when a device buffer is absent).
    ``seeded_cpu`` always uses NumPy. ``open3d`` uses Open3D on CPU.
    Legacy ``numpy`` is an alias for ``seeded``.
    """
    backend = normalize_ransac_backend(backend)

    if backend == "seeded_cpu":
        return ransac_plane(
            points,
            threshold,
            n_iterations,
            seed,
            n_hypo_points,
            return_inlier_mask=return_inlier_mask,
        )

    if backend == "open3d":
        return ransac_plane_open3d(points, threshold, n_iterations, seed)

    # seeded: prefer GPU
    if device_points is not None and device_points.ctx.name == "cupy":
        return ransac_plane_cupy(
            points,
            threshold,
            n_iterations,
            seed,
            n_hypo_points,
            device_points.ctx,
            pts_dev=device_points.pts,
            return_inlier_mask=return_inlier_mask,
        )

    # Prefer cupy when available; fall back to caller compute / numpy.
    if cupy_available():
        try:
            ctx = get_context("cupy", n_points=len(points))
            return ransac_plane_cupy(
                points,
                threshold,
                n_iterations,
                seed,
                n_hypo_points,
                ctx,
                return_inlier_mask=return_inlier_mask,
            )
        except Exception:
            pass

    ctx = get_context(compute_backend, n_points=len(points))
    if ctx.name == "cupy":
        return ransac_plane_cupy(
            points,
            threshold,
            n_iterations,
            seed,
            n_hypo_points,
            ctx,
            return_inlier_mask=return_inlier_mask,
        )
    return ransac_plane(
        points,
        threshold,
        n_iterations,
        seed,
        n_hypo_points,
        return_inlier_mask=return_inlier_mask,
    )
