"""Plane pick candidates."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from cloudet.core.calculation_errors import SurfaceExtractionRefused
from cloudet.core.array_backend import DevicePoints, get_context
from cloudet.core.mainplane import label_components
from cloudet.core.plane_geometry import inplane_basis
from cloudet.core.plane import Plane, fit_plane_lsq, run_ransac


@dataclass(frozen=True)
class PickParams:
    """Units: mm."""

    local_radius_mm: float = 10.0
    local_distance_threshold_mm: float = 0.5
    local_ransac_iterations: int = 500
    min_neighbor_points: int = 200
    min_local_inliers: int = 100
    accumulate_threshold_mm: float = 1.0
    connect: bool = True  # restrict to the component containing the click
    cell_size_mm: float = 5.0
    min_points_per_cell: int = 3
    ransac_backend: str = "seeded"  # seeded (GPU) | seeded_cpu | open3d
    compute_backend: str = "auto"  # auto | numpy | cupy (Fit / Pick / UV)
    seed: int = 0
    # Progressive expand + refit (diagonal-cut mitigation)
    expand_step_mm: float = 25.0  # 0 disables progressive refine
    max_expand_rounds: int = 40
    max_inplane_radius_mm: float | None = None  # None = bounded by connectivity only
    refine_max_points: int = 300_000  # subsample cap for progressive rounds
    # Full-resolution accumulate <-> refit passes (corrects a tilted seed)
    final_refit_rounds: int = 3
    final_refit_tolerance: float = 0.01  # stop when the region changes < 1%

    def on_device(self, backend: str) -> PickParams:
        """Apply a resolved device to the built-in sampler and plane fit."""
        sampler = "seeded_cpu" if backend == "numpy" and self.ransac_backend == "seeded" else self.ransac_backend
        return replace(self, compute_backend=backend, ransac_backend=sampler)


def _plane_distances(
    points: np.ndarray,
    plane: Plane,
    compute_backend: str = "auto",
    *,
    device_points: DevicePoints | None = None,
) -> np.ndarray:
    ctx = get_context(compute_backend, n_points=len(points))
    if ctx.name == "cupy":
        xp = ctx.xp
        pts = device_points.pts if device_points is not None else ctx.to_device(points)
        normal = xp.asarray(plane.normal, dtype=xp.float64)
        return ctx.asnumpy(xp.abs(pts @ normal + plane.d))
    return plane.distances(points)


def _slab_candidate_indices(
    points: np.ndarray,
    plane: Plane,
    params: PickParams,
    inplane_radius_mm: float | None,
    clicked: np.ndarray,
    compute_backend: str = "auto",
    *,
    device_points: DevicePoints | None = None,
) -> np.ndarray:
    """Distance slab (+ optional in-plane cap) without connectivity."""
    ctx = get_context(compute_backend, n_points=len(points))
    if ctx.name == "cupy" and device_points is not None:
        xp = ctx.xp
        pts = device_points.pts
        normal = xp.asarray(plane.normal, dtype=xp.float64)
        mask = xp.abs(pts @ normal + plane.d) <= params.accumulate_threshold_mm
        if inplane_radius_mm is not None and np.isfinite(inplane_radius_mm):
            clicked_g = xp.asarray(clicked, dtype=xp.float64)
            u, v = inplane_basis(plane.normal)
            u_g = xp.asarray(u, dtype=xp.float64)
            v_g = xp.asarray(v, dtype=xp.float64)
            delta = pts - clicked_g
            rad = xp.hypot(delta @ u_g, delta @ v_g)
            mask &= rad <= float(inplane_radius_mm)
        return ctx.asnumpy(xp.flatnonzero(mask))

    dists = _plane_distances(
        points, plane, compute_backend, device_points=device_points
    )
    mask = dists <= params.accumulate_threshold_mm
    if inplane_radius_mm is not None and np.isfinite(inplane_radius_mm):
        mask &= _inplane_radius(points, plane, clicked) <= inplane_radius_mm
    return np.flatnonzero(mask)


def fit_pick_seed_plane(
    neighbors: np.ndarray, params: PickParams, *, compute_backend: str = "auto"
) -> Plane:
    """Fit the clicked neighborhood after checking its point support."""
    if len(neighbors) < params.min_neighbor_points:
        raise SurfaceExtractionRefused(
            f"too few neighbor points: {len(neighbors)} < {params.min_neighbor_points}"
        )
    plane, inlier_mask = run_ransac(
        neighbors,
        threshold=params.local_distance_threshold_mm,
        n_iterations=params.local_ransac_iterations,
        seed=params.seed,
        backend=params.ransac_backend,
        compute_backend=compute_backend,
    )
    n_in = int(np.count_nonzero(inlier_mask))
    if n_in < params.min_local_inliers:
        raise SurfaceExtractionRefused(f"too few local inliers: {n_in} < {params.min_local_inliers}")
    return fit_plane_lsq(neighbors[inlier_mask], compute_backend=compute_backend)


def _inplane_radius(points: np.ndarray, plane: Plane, clicked: np.ndarray) -> np.ndarray:
    """In-plane radial distance from ``clicked`` for each point."""
    u, v = inplane_basis(plane.normal)
    clicked = np.asarray(clicked, dtype=np.float64)
    delta = points - clicked
    uu = delta @ u
    vv = delta @ v
    return np.hypot(uu, vv)


def connected_pick_indices(
    points: np.ndarray,
    candidate_idx: np.ndarray,
    plane: Plane,
    clicked: np.ndarray,
    params: PickParams,
    *,
    compute_backend: str = "auto",
    device_points: DevicePoints | None = None,
) -> np.ndarray:
    """Keep only candidates in the in-plane component containing the click.

    Uses the caller's ``cell_size_mm`` / ``min_points_per_cell`` as-is (no
    auto-coarsening). Intermediate pick stages already skip connectivity;
    this final pass must stay fine enough to separate coplanar faces.
    """
    pts = points[candidate_idx]
    u, v = inplane_basis(plane.normal)
    center = pts.mean(axis=0)
    uu = (pts - center) @ u
    vv = (pts - center) @ v

    n_in = len(candidate_idx)
    ctx = get_context(compute_backend, n_points=n_in)
    cs = float(params.cell_size_mm)
    min_pts = int(params.min_points_per_cell)

    if ctx.name == "cupy" and n_in >= 1_000:
        counts, center_np, iu_np, iv_np, umin_f, vmin_f = _device_cell_counts(
            points, candidate_idx, (u, v), cs, ctx, device_points)
    else:
        iu_np = np.floor((uu - uu.min()) / cs).astype(np.int64)
        iv_np = np.floor((vv - vv.min()) / cs).astype(np.int64)
        shape = (int(iu_np.max()) + 1, int(iv_np.max()) + 1)
        counts = np.bincount(iu_np * shape[1] + iv_np, minlength=shape[0] * shape[1]).reshape(shape)
        center_np = center
        umin_f = float(uu.min())
        vmin_f = float(vv.min())

    occupied = counts >= min_pts
    labels = label_components(occupied)
    if labels.max() == 0:
        return candidate_idx

    clicked = np.asarray(clicked, dtype=np.float64)
    ci = int(np.floor(((clicked - center_np) @ u - umin_f) / cs))
    cj = int(np.floor(((clicked - center_np) @ v - vmin_f) / cs))
    main = 0
    if 0 <= ci < labels.shape[0] and 0 <= cj < labels.shape[1]:
        main = int(labels[ci, cj])
    if main == 0:
        sizes = np.bincount(labels.ravel(), weights=counts.ravel())
        main = int(np.argmax(sizes[1:])) + 1

    keep = labels[iu_np, iv_np] == main
    return candidate_idx[keep]


def _device_cell_counts(points, candidate_idx, basis, cell_size, context, device_points):
    """Project the candidates and count their grid cells on the device."""
    xp = context.xp
    device_coords = device_points.pts if device_points is not None else context.to_device(points)
    mask = xp.zeros(len(points), dtype=xp.bool_)
    mask[candidate_idx] = True
    candidates = device_coords[mask]
    u, v = (xp.asarray(axis, dtype=xp.float64) for axis in basis)
    center = candidates.mean(axis=0)
    uu = (candidates - center) @ u
    vv = (candidates - center) @ v
    u_min = float(uu.min().item())
    v_min = float(vv.min().item())
    iu = xp.floor((uu - u_min) / cell_size).astype(xp.int64)
    iv = xp.floor((vv - v_min) / cell_size).astype(xp.int64)
    grid_shape = (int(iu.max().item()) + 1, int(iv.max().item()) + 1)
    counts = xp.zeros(grid_shape, dtype=xp.int64)
    xp.add.at(counts, (iu, iv), 1)
    return (context.asnumpy(counts), context.asnumpy(center),
            context.asnumpy(iu), context.asnumpy(iv), u_min, v_min)


def select_plane_pick_candidates(
    points: np.ndarray,
    plane: Plane,
    clicked: np.ndarray,
    params: PickParams,
    inplane_radius_mm: float | None,
    *,
    connect: bool | None = None,
    compute_backend: str = "auto",
    device_points: DevicePoints | None = None,
) -> np.ndarray:
    """Slab (+ optional in-plane radius) (+ optional connectivity)."""
    candidate_idx = _slab_candidate_indices(
        points,
        plane,
        params,
        inplane_radius_mm,
        clicked,
        compute_backend,
        device_points=device_points,
    )
    if len(candidate_idx) == 0:
        return candidate_idx
    do_connect = params.connect if connect is None else bool(connect)
    if do_connect:
        candidate_idx = connected_pick_indices(
            points,
            candidate_idx,
            plane,
            clicked,
            params,
            compute_backend=compute_backend,
            device_points=device_points,
        )
    return candidate_idx


def sample_pick_indices(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample ``size`` distinct indices from ``0..n-1`` without ``choice`` on huge n."""
    size = int(min(size, n))
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    if size >= n:
        return np.arange(n, dtype=np.int64)
    if size * 8 < n:
        # The sorted distinct draws so far, as np.unique would give them, but
        # from a mark per index instead of re-sorting every round.
        seen = np.zeros(n, dtype=bool)
        buf = np.empty(0, dtype=np.int64)
        while len(buf) < size:
            need = size - len(buf)
            draw = rng.integers(0, n, size=max(need * 2, need + 1024), dtype=np.int64)
            seen[draw] = True
            buf = np.flatnonzero(seen)
        rng.shuffle(buf)
        return buf[:size]
    return rng.choice(n, size=size, replace=False).astype(np.int64, copy=False)
