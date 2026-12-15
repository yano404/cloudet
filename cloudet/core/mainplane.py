"""Isolate and fit the connected planar component containing the pick.

A bounded refit first finds the plane's inliers. A grid in that plane
separates distant coplanar patches before fitting the selected component.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from cloudet.core.array_backend import DevicePoints, get_context
from cloudet.core.constants import GPU_CONNECTIVITY_MIN_POINTS
from cloudet.core.plane import FitResult, Plane, PlaneFitOptions, robust_fit_plane, run_ransac
from cloudet.core.plane_components import label_components, plane_grid_cell, select_main_component
from cloudet.core.plane_geometry import inplane_basis

__all__ = [
    "MainPlaneParams",
    "MainPlaneResult",
    "extract_main_plane",
    "inplane_basis",
]


@dataclass(frozen=True)
class MainPlaneParams:
    """All lengths in mm."""

    # step 1: RANSAC seed
    ransac_threshold_mm: float = 0.3
    ransac_iterations: int = 1000
    ransac_backend: str = "seeded"  # seeded (GPU) | seeded_cpu | open3d
    seed: int = 0
    # step 2/4: robust refit
    sigma_factor: float = 3.0
    max_threshold_mm: float = 0.3  # ceiling for the adaptive threshold
    max_iterations: int = 100
    compute_backend: str = "auto"  # auto | numpy | cupy
    # step 3: connectivity
    cell_size_mm: float = 5.0
    min_points_per_cell: int = 5
    # step 5: quality gates
    ok_mad_sigma_mm: float = 0.10  # <= nominal-ish noise -> ok
    fail_mad_sigma_mm: float = 0.25  # above this -> fail
    min_main_fraction: float = 0.2  # main component vs all inliers
    min_points: int = 1000
    fit_max_points: int = 300_000  # subsample cap for iterative robust refit
    skip_ransac_min_points: int = 50_000  # reuse picker coarse plane above this


@dataclass
class MainPlaneResult:
    """Plane, selected input rows and quality of the connected fit."""

    plane: Plane
    fit: FitResult  # final fit on the main component
    main_mask: np.ndarray  # bool mask on the input points
    status: str  # "ok" | "suspect" | "fail"
    reasons: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    @property
    def n_main(self) -> int:
        """Count the input points in the selected planar component."""
        return int(np.count_nonzero(self.main_mask))


def _connectivity_main_mask(
    points: np.ndarray,
    inlier_mask: np.ndarray,
    normal: np.ndarray,
    clicked: np.ndarray | None,
    params: MainPlaneParams,
    device_points: DevicePoints | None = None,
) -> tuple[np.ndarray, dict, list[str]]:
    """In-plane grid connectivity: return ``main_mask`` on full ``points``."""
    point_count = len(points)
    axes = inplane_basis(normal)
    inlier_count = int(np.count_nonzero(inlier_mask))
    context = (
        device_points.ctx
        if device_points is not None
        else get_context(params.compute_backend, n_points=inlier_count)
    )
    counts, center, cells_u, cells_v, lower_u, lower_v = _inlier_grid(
        points, inlier_mask, axes, params.cell_size_mm, context, device_points, inlier_count,
    )
    occupied = counts >= params.min_points_per_cell
    labels = label_components(occupied)
    component_count = int(labels.max())
    diagnostics = {"n_components": component_count}

    if component_count == 0:
        main_mask = np.zeros(point_count, dtype=bool)
        main_mask[inlier_mask] = True
        return main_mask, diagnostics, ["no_occupied_cells"]

    clicked_cell = None if clicked is None else plane_grid_cell(
        clicked, center, axes, params.cell_size_mm, (lower_u, lower_v),
    )
    main_label, missed = select_main_component(counts, labels, clicked_cell)
    reasons = ["click_not_on_component_using_largest"] if missed else []
    point_in_main = labels[cells_u, cells_v] == main_label
    diagnostics["main_fraction_of_inliers"] = float(point_in_main.mean())
    main_mask = np.zeros(point_count, dtype=bool)
    main_mask[np.flatnonzero(inlier_mask)] = point_in_main
    return main_mask, diagnostics, reasons


def _inlier_grid(points, inlier_mask, axes, cell_mm, context, device_points, inlier_count):
    """Count projected inliers per grid cell and return their cell indices."""
    axis_u, axis_v = axes
    if context.name == "cupy" and inlier_count >= GPU_CONNECTIVITY_MIN_POINTS:
        array_module = context.xp
        gpu_points = device_points.pts if device_points is not None else context.to_device(points)
        gpu_mask = context.to_device_bool(inlier_mask)
        inliers = gpu_points[gpu_mask]
        gpu_axis_u = array_module.asarray(axis_u, dtype=array_module.float64)
        gpu_axis_v = array_module.asarray(axis_v, dtype=array_module.float64)
        gpu_center = inliers.mean(axis=0)
        projected_u = (inliers - gpu_center) @ gpu_axis_u
        projected_v = (inliers - gpu_center) @ gpu_axis_v
        lower_u = float(projected_u.min().item())
        lower_v = float(projected_v.min().item())
        gpu_cells_u = array_module.floor((projected_u - lower_u) / cell_mm).astype(array_module.int64)
        gpu_cells_v = array_module.floor((projected_v - lower_v) / cell_mm).astype(array_module.int64)
        grid_shape = (int(gpu_cells_u.max().item()) + 1, int(gpu_cells_v.max().item()) + 1)
        gpu_counts = array_module.zeros(grid_shape, dtype=array_module.int64)
        array_module.add.at(gpu_counts, (gpu_cells_u, gpu_cells_v), 1)
        counts = context.asnumpy(gpu_counts)
        center = context.asnumpy(gpu_center)
        cells_u = context.asnumpy(gpu_cells_u)
        cells_v = context.asnumpy(gpu_cells_v)
    else:
        inliers = points[inlier_mask]
        center = inliers.mean(axis=0)
        projected_u = (inliers - center) @ axis_u
        projected_v = (inliers - center) @ axis_v
        lower_u = float(projected_u.min())
        lower_v = float(projected_v.min())
        cells_u = np.floor((projected_u - lower_u) / cell_mm).astype(np.int64)
        cells_v = np.floor((projected_v - lower_v) / cell_mm).astype(np.int64)
        grid_shape = (int(cells_u.max()) + 1, int(cells_v.max()) + 1)
        counts = np.zeros(grid_shape, dtype=np.int64)
        np.add.at(counts, (cells_u, cells_v), 1)

    return counts, center, cells_u, cells_v, lower_u, lower_v


def _bounded_robust_fit(
    points,
    params: MainPlaneParams,
    init: Plane,
    *,
    device_points: DevicePoints | None = None,
    fit_mask: np.ndarray | None = None,
) -> FitResult:
    """Adaptive robust fit, but never let the threshold exceed the ceiling."""
    options = PlaneFitOptions(
        sigma_factor=params.sigma_factor,
        max_iterations=params.max_iterations,
        min_inlier_fraction=0.0,
        max_fit_points=params.fit_max_points,
        seed=params.seed,
    )
    fit = robust_fit_plane(points, options=options, init=init, compute_backend=params.compute_backend,
                           device_points=device_points, fit_mask=fit_mask)
    if fit.threshold > params.max_threshold_mm:
        fixed = replace(options, threshold=params.max_threshold_mm)
        fit = robust_fit_plane(points, options=fixed, init=init, compute_backend=params.compute_backend,
                               device_points=device_points, fit_mask=fit_mask)
    return fit


def extract_main_plane(
    points: np.ndarray,
    params: MainPlaneParams = MainPlaneParams(),
    clicked: np.ndarray | None = None,
    coarse_plane: np.ndarray | None = None,
) -> MainPlaneResult:
    """Fit the main connected plane and report the quality of that fit."""
    points = np.asarray(points, dtype=np.float64)
    diagnostics = {}
    device_points = DevicePoints.create(points, params.compute_backend)
    seed = _seed_plane(points, params, coarse_plane, device_points, diagnostics)
    fit = _bounded_robust_fit(points, params, init=seed, device_points=device_points)
    diagnostics.update(stage2_threshold_mm=fit.threshold, stage2_n_inliers=fit.n_inliers)
    if fit.n_inliers < max(3, params.min_points):
        return MainPlaneResult(
            plane=fit.plane, fit=fit, main_mask=fit.inlier_mask,
            status="fail", reasons=["too_few_inliers_after_refit"], diagnostics=diagnostics,
        )
    return _fit_main_component(points, fit, clicked, params, device_points, diagnostics)


def _seed_plane(points, params, coarse_plane, device_points, diagnostics):
    """Use the coarse plane when allowed or when the hypothesis search fails."""
    if coarse_plane is not None and len(points) >= int(params.skip_ransac_min_points):
        seed_plane = Plane.from_array(coarse_plane)
        diagnostics["ransac_skipped"] = True
    else:
        try:
            seed_plane, _ = run_ransac(
                points,
                threshold=params.ransac_threshold_mm,
                n_iterations=params.ransac_iterations,
                seed=params.seed,
                backend=params.ransac_backend,
                compute_backend=params.compute_backend,
                device_points=device_points,
                return_inlier_mask=False,
            )
            diagnostics["ransac_skipped"] = False
        except ValueError:
            if coarse_plane is None:
                raise
            seed_plane = Plane.from_array(coarse_plane)
            diagnostics["ransac_skipped"] = True

    return seed_plane


def _fit_main_component(points, initial_fit, clicked, params, device_points, diagnostics):
    """Refit only the component connected to the pick."""
    inlier_mask = initial_fit.inlier_mask
    main_mask, connectivity, connectivity_reasons = _connectivity_main_mask(
        points,
        inlier_mask,
        initial_fit.plane.normal,
        clicked,
        params,
        device_points=device_points,
    )
    reasons = list(connectivity_reasons)
    diagnostics.update(connectivity)
    main_fraction = connectivity.get("main_fraction_of_inliers", 1.0)

    if connectivity.get("n_components", 0) == 0:
        return MainPlaneResult(
            plane=initial_fit.plane, fit=initial_fit, main_mask=main_mask,
            status="fail", reasons=reasons, diagnostics=diagnostics,
        )

    if np.count_nonzero(main_mask) < max(3, params.min_points):
        return MainPlaneResult(
            plane=initial_fit.plane, fit=initial_fit, main_mask=main_mask,
            status="fail", reasons=reasons + ["main_component_too_small"], diagnostics=diagnostics,
        )

    fit = _bounded_robust_fit(
        points,
        params,
        init=initial_fit.plane,
        device_points=device_points,
        fit_mask=main_mask,
    )
    status = _component_quality(fit, main_fraction, params, reasons)
    return MainPlaneResult(
        plane=fit.plane, fit=fit, main_mask=fit.inlier_mask,
        status=status, reasons=reasons, diagnostics=diagnostics,
    )


def _component_quality(fit, main_fraction, params, reasons):
    """Apply the quality limits to the final component."""
    mad = fit.stats_inliers["mad_sigma"]
    status = "ok"
    if not fit.converged:
        status = "suspect"
        reasons.append("not_converged")
    if main_fraction < params.min_main_fraction:
        status = "suspect"
        reasons.append("main_component_minor_fraction")
    if mad > params.ok_mad_sigma_mm:
        status = "suspect" if status == "ok" else status
        reasons.append("mad_sigma_above_ok")
    if mad > params.fail_mad_sigma_mm:
        status = "fail"
        reasons.append("mad_sigma_above_fail")

    return status
