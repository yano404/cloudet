"""Point display."""

from __future__ import annotations

import numpy as np
from cloudet.core.array_backend import cupy_available, get_context
from cloudet.core.open3d_backend import load_open3d


_DISPLAY_WORK_CAP = 8_000_000


def _precap_points(points: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Subset so display downsample never walks the full cloud.

    Uses a strided sample rather than ``choice(..., replace=False)``, which
    can permute all N indices in RAM.
    """
    n = len(points)
    cap = int(cap)
    if n <= cap:
        return points
    idx = np.linspace(0, n - 1, cap, dtype=np.int64)
    return points[idx]


def _voxel_downsample_indices_numpy(points: np.ndarray, voxel_size: float) -> np.ndarray:
    ijk = np.floor((points - points.min(axis=0)) / voxel_size).astype(np.int64)
    dims = ijk.max(axis=0) + 1
    keys = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, first = np.unique(keys, return_index=True)
    return np.sort(first)


def voxel_downsample_indices(
    points: np.ndarray,
    voxel_size: float,
    *,
    compute_backend: str = "auto",
) -> np.ndarray:
    """Indices of one representative point per occupied voxel."""
    points = np.asarray(points, dtype=np.float64)
    if voxel_size <= 0:
        return np.arange(len(points))
    ctx = get_context(compute_backend, n_points=len(points))
    if ctx.name == "cupy":
        try:
            return _voxel_downsample_indices_cupy(points, voxel_size, ctx)
        except RuntimeError:
            return _voxel_downsample_indices_numpy(points, voxel_size)
    return _voxel_downsample_indices_numpy(points, voxel_size)


def _voxel_downsample_indices_cupy(
    points: np.ndarray, voxel_size: float, ctx
) -> np.ndarray:
    xp = ctx.xp
    pts = ctx.to_device(points)
    origin = pts.min(axis=0)
    ijk = xp.floor((pts - origin) / voxel_size).astype(xp.int64)
    dims = ijk.max(axis=0) + 1
    keys = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    keys_np = ctx.asnumpy(keys)
    _, first = np.unique(keys_np, return_index=True)
    return np.sort(first)


def display_indices(
    points: np.ndarray,
    voxel_size: float,
    max_points: int,
    seed: int = 0,
    *,
    compute_backend: str = "auto",
) -> np.ndarray:
    """Indices for display: optional voxel filter then a hard random cap."""
    idx = voxel_downsample_indices(
        points, voxel_size, compute_backend=compute_backend
    )
    if len(idx) > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=max_points, replace=False))
    return idx


def resolve_display_backend(backend: str = "auto") -> str:
    """Return ``'cupy'``, ``'open3d'``, or ``'numpy'``."""
    backend = (backend or "auto").lower()
    if backend == "numpy":
        return "numpy"
    if backend == "cupy":
        if not cupy_available():
            raise ImportError(
                "display downsample backend 'cupy' requested but CuPy/CUDA "
                "is not available (pip install cupy-cuda12x, or use "
                "backend='auto'/'numpy'/'open3d')"
            )
        return "cupy"
    if backend == "open3d":
        try:
            load_open3d()
        except ImportError as e:
            raise ImportError(
                "display downsample backend 'open3d' requested but open3d "
                "is not installed (pip install open3d, or use backend='numpy'/'auto')"
            ) from e
        return "open3d"
    if backend == "auto":
        # NumPy voxel decimation is as fast as Open3D's here (15.7M points:
        # 1.1 s vs 1.5 s on an M3) and needs no 1–2 s ``import open3d``
        # (which pulls in open3d.ml and scikit-learn) on the first scan switch.
        return "cupy" if cupy_available() else "numpy"
    raise ValueError(
        f"unknown display downsample backend {backend!r} "
        "(choose from auto, numpy, open3d, cupy)"
    )


def _cap_points(points: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    if len(points) <= max_points:
        return points
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(points), size=max_points, replace=False))
    return points[keep]


def _display_xyz_open3d(
    points: np.ndarray, voxel_size: float, max_points: int, seed: int
) -> np.ndarray:
    o3d = load_open3d()

    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return points.reshape(0, 3)

    # Open3D voxel_down_sample is C++ and typically much faster than the
    # numpy unique path on tens of millions of points. It does not retain
    # original indices; that is fine for display-only geometry.
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)
    out = np.asarray(pcd.points, dtype=np.float64)
    return _cap_points(out, int(max_points), seed)


def display_xyz(
    points: np.ndarray,
    voxel_size: float,
    max_points: int,
    seed: int = 0,
    backend: str = "auto",
) -> np.ndarray:
    """Return ``(M, 3)`` points for display (voxel + hard cap).

    ``backend``: ``auto`` (CuPy if available, else numpy), ``numpy``,
    ``open3d``, or ``cupy``.
    """
    points = np.asarray(points, dtype=np.float64)
    resolved = resolve_display_backend(backend)
    work_cap = min(_DISPLAY_WORK_CAP, max(int(max_points) * 4, int(max_points)))
    if len(points) > work_cap:
        points = _precap_points(points, work_cap, seed)
    if resolved == "open3d":
        return _display_xyz_open3d(points, voxel_size, max_points, seed)
    compute = "cupy" if resolved == "cupy" else "numpy"
    idx = display_indices(
        points,
        voxel_size,
        max_points,
        seed=seed,
        compute_backend=compute,
    )
    return points[idx]
