"""Select plane hypotheses by the number of points near them."""

from __future__ import annotations

from functools import partial

import numpy as np
from cloudet.core.calculation_errors import DegenerateGeometry
from cloudet.core.array_backend import ArrayContext, DevicePoints, cupy_available, get_context
from cloudet.core.open3d_backend import load_open3d
from cloudet.core.plane_geometry import Plane

# Below this cross-product norm, a sample of three points does not define a plane.
_MIN_TRIPLET_NORMAL = 1e-12


def _triplet_normals(samples):
    edge_first = samples[:, 1] - samples[:, 0]
    edge_second = samples[:, 2] - samples[:, 0]
    normals = np.cross(edge_first, edge_second)
    normal_lengths = np.linalg.norm(normals, axis=1)
    return normals, normal_lengths, normal_lengths > _MIN_TRIPLET_NORMAL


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

    The method generates and scores hypotheses on a random subset of at most
    ``n_hypo_points`` points. It checks the full input only for the winning
    plane, when the caller needs its inlier mask.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("need at least 3 points")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    random = np.random.default_rng(seed)
    if n_hypo_points is not None and len(points) > n_hypo_points:
        subset_indices = random.choice(len(points), size=n_hypo_points, replace=False)
        scoring_points = points[subset_indices]
    else:
        scoring_points = points

    samples = scoring_points[random.integers(0, len(scoring_points), size=(n_iterations, 3))]
    normals, normal_lengths, valid = _triplet_normals(samples)
    normals[valid] /= normal_lengths[valid, None]
    offsets = -np.einsum("ij,ij->i", normals, samples[:, 0])

    best_index, best_count = -1, -1
    for index in np.flatnonzero(valid):
        inlier_count = int(np.count_nonzero(
            np.abs(scoring_points @ normals[index] + offsets[index]) <= threshold,
        ))
        if inlier_count > best_count:
            best_count, best_index = inlier_count, index
    if best_index < 0:
        raise DegenerateGeometry("RANSAC failed: no valid hypothesis")

    plane = Plane(normals[best_index], float(offsets[best_index]))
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
    arrays = ctx.xp
    points = np.asarray(points, dtype=np.float64)
    device_points = pts_dev if pts_dev is not None else ctx.to_device(points)
    random = np.random.default_rng(seed)
    point_count = len(points)
    if n_hypo_points is not None and point_count > n_hypo_points:
        subset_indices = random.choice(point_count, size=n_hypo_points, replace=False)
        scoring_points = device_points[subset_indices]
        host_scoring_points = points[subset_indices]
    else:
        scoring_points = device_points
        host_scoring_points = points

    samples = host_scoring_points[random.integers(0, len(host_scoring_points), size=(n_iterations, 3))]
    normals, normal_lengths, valid = _triplet_normals(samples)
    if not np.any(valid):
        raise DegenerateGeometry("RANSAC failed: no valid hypothesis")
    normals[valid] /= normal_lengths[valid, None]
    offsets = -np.einsum("ij,ij->i", normals, samples[:, 0])

    valid_indices = np.flatnonzero(valid)
    device_normals = arrays.asarray(normals[valid], dtype=arrays.float64)
    device_offsets = arrays.asarray(offsets[valid], dtype=arrays.float64)
    distances = arrays.abs(scoring_points @ device_normals.T + device_offsets)
    inlier_counts = (distances <= threshold).sum(axis=0)
    best_valid_index = int(arrays.argmax(inlier_counts).item())
    best_index = int(valid_indices[best_valid_index])

    plane = Plane(normals[best_index], float(offsets[best_index]))
    if not return_inlier_mask:
        return plane, np.empty(0, dtype=bool)
    device_normal = arrays.asarray(plane.normal, dtype=arrays.float64)
    inlier_mask = arrays.abs(device_points @ device_normal + plane.d) <= threshold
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
        o3d = load_open3d()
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
        o3d.utility.random.seed(int(seed))
    except AttributeError as error:
        raise ImportError("RANSAC backend 'open3d' cannot set a random seed in this installation") from error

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

    cpu = partial(ransac_plane, points, threshold, n_iterations, seed, n_hypo_points,
                  return_inlier_mask=return_inlier_mask)
    if backend == "seeded_cpu":
        return cpu()
    if backend == "open3d":
        return ransac_plane_open3d(points, threshold, n_iterations, seed)

    gpu = partial(ransac_plane_cupy, points, threshold, n_iterations, seed, n_hypo_points,
                  return_inlier_mask=return_inlier_mask)
    if device_points is not None and device_points.ctx.name == "cupy":
        return gpu(device_points.ctx, pts_dev=device_points.pts)

    if cupy_available():
        try:
            return gpu(get_context("cupy", n_points=len(points)))
        except Exception:
            pass

    context = get_context(compute_backend, n_points=len(points))
    return gpu(context) if context.name == "cupy" else cpu()
