"""Find points near a picked plane and keep the component at the click."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from cloudet.core.calculation_errors import SurfaceExtractionRefused
from cloudet.core.array_backend import DevicePoints, get_context
from cloudet.core.plane_components import label_components, plane_grid_cell, select_main_component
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
    context = get_context(compute_backend, n_points=len(points))
    if context.name == "cupy":
        arrays = context.xp
        coordinates = device_points.pts if device_points is not None else context.to_device(points)
        normal = arrays.asarray(plane.normal, dtype=arrays.float64)
        return context.asnumpy(arrays.abs(coordinates @ normal + plane.d))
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
    context = get_context(compute_backend, n_points=len(points))
    if context.name == "cupy" and device_points is not None:
        arrays = context.xp
        coordinates = device_points.pts
        normal = arrays.asarray(plane.normal, dtype=arrays.float64)
        mask = arrays.abs(coordinates @ normal + plane.d) <= params.accumulate_threshold_mm
        if inplane_radius_mm is not None and np.isfinite(inplane_radius_mm):
            device_click = arrays.asarray(clicked, dtype=arrays.float64)
            u, v = (arrays.asarray(axis, dtype=arrays.float64) for axis in inplane_basis(plane.normal))
            displacement = coordinates - device_click
            radius = arrays.hypot(displacement @ u, displacement @ v)
            mask &= radius <= float(inplane_radius_mm)
        return context.asnumpy(arrays.flatnonzero(mask))

    distances = _plane_distances(
        points, plane, compute_backend, device_points=device_points
    )
    mask = distances <= params.accumulate_threshold_mm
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
    inlier_count = int(np.count_nonzero(inlier_mask))
    if inlier_count < params.min_local_inliers:
        raise SurfaceExtractionRefused(f"too few local inliers: {inlier_count} < {params.min_local_inliers}")
    return fit_plane_lsq(neighbors[inlier_mask], compute_backend=compute_backend)


def _inplane_radius(points: np.ndarray, plane: Plane, clicked: np.ndarray) -> np.ndarray:
    """In-plane radial distance from ``clicked`` for each point."""
    u, v = inplane_basis(plane.normal)
    clicked = np.asarray(clicked, dtype=np.float64)
    displacement = points - clicked
    return np.hypot(displacement @ u, displacement @ v)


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
    candidates = points[candidate_idx]
    u, v = inplane_basis(plane.normal)
    center = candidates.mean(axis=0)
    projected_u = (candidates - center) @ u
    projected_v = (candidates - center) @ v

    candidate_count = len(candidate_idx)
    context = get_context(compute_backend, n_points=candidate_count)
    cell_size = float(params.cell_size_mm)
    minimum_points = int(params.min_points_per_cell)

    if context.name == "cupy" and candidate_count >= 1_000:
        counts, center, cells_u, cells_v, minimum_u, minimum_v = _device_cell_counts(
            points, candidate_idx, (u, v), cell_size, context, device_points,
        )
    else:
        cells_u = np.floor((projected_u - projected_u.min()) / cell_size).astype(np.int64)
        cells_v = np.floor((projected_v - projected_v.min()) / cell_size).astype(np.int64)
        shape = (int(cells_u.max()) + 1, int(cells_v.max()) + 1)
        counts = np.bincount(cells_u * shape[1] + cells_v, minlength=shape[0] * shape[1]).reshape(shape)
        minimum_u = float(projected_u.min())
        minimum_v = float(projected_v.min())

    occupied = counts >= minimum_points
    labels = label_components(occupied)
    if labels.max() == 0:
        return candidate_idx

    clicked_cell = plane_grid_cell(clicked, center, (u, v), cell_size, (minimum_u, minimum_v))
    main_label, _ = select_main_component(counts, labels, clicked_cell)
    keep = labels[cells_u, cells_v] == main_label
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
