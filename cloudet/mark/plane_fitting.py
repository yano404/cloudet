"""Fit picked surfaces and prepare their records for the project model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from cloudet.core.constants import FIT_MAX_THRESHOLD_MM
from cloudet.core.mainplane import MainPlaneParams, extract_main_plane
from cloudet.core.multiplane import MultiPlaneParams, bimodality_flag, extract_planes, plane_region_rows
from cloudet.data.schema import plane_to_json
from cloudet.mark.plane_state import PlaneRegion, thaw


def fit_plane(cloud: np.ndarray, region: PlaneRegion, *, ransac_backend: str, compute_backend: str) -> dict:
    """Fit one picked region and retain its measured circles."""
    extraction = _fit_one_plane(cloud[region.indices], region, ransac_backend, compute_backend)
    fit = thaw(region.fit) if region.fit else {}
    fit["plane"] = _plane_record(extraction, compute_backend)
    fit.setdefault("circles", [])
    return fit


def separate_planes(cloud: np.ndarray, region: PlaneRegion, *, ransac_backend: str, compute_backend: str):
    """Fit nearby surfaces and return each surface's own cloud indices and fit."""
    defaults = MultiPlaneParams()
    params = MultiPlaneParams(plane=replace(
        defaults.plane, ransac_backend=ransac_backend, max_threshold_mm=FIT_MAX_THRESHOLD_MM,
        compute_backend=compute_backend,
    ))
    extractions = extract_planes(
        cloud[region.indices], params, clicked=region.clicked, coarse_plane=region.coarse_plane,
    )
    if len(extractions) <= 1:
        return ()
    separated = []
    for extraction in extractions:
        indices, _rows = plane_region_rows(region.indices, extraction["mask"])
        geometry = _plane_record(extraction, compute_backend)
        geometry["inlier_local"] = np.arange(len(indices), dtype=np.int64)
        separated.append((indices, {"plane": geometry, "circles": []}))
    return tuple(separated)


def _fit_one_plane(points: np.ndarray, plane: PlaneRegion, ransac_backend: str, compute_backend: str) -> dict:
    params = MainPlaneParams(
        ransac_backend=ransac_backend, max_threshold_mm=FIT_MAX_THRESHOLD_MM,
        compute_backend=compute_backend,
    )
    result = extract_main_plane(points, params, clicked=plane.clicked, coarse_plane=plane.coarse_plane)
    spread = result.fit.stats_inliers["mad_sigma"]
    return {
        "result": result,
        "mask": result.main_mask,
        "n_points": result.n_main,
        "bimodal": bool(bimodality_flag(result.plane.signed_distances(points[result.main_mask]), spread)),
    }


def _plane_record(plane: dict, compute_backend: str) -> dict:
    result = plane["result"]
    return {
        "compute_backend": compute_backend,
        **plane_to_json(result.plane),
        "n_points": plane["n_points"],
        "status": result.status,
        "reasons": result.reasons,
        "bimodal": plane["bimodal"],
        "mad_sigma_mm": result.fit.stats_inliers["mad_sigma"],
        "threshold_mm": result.fit.threshold,
        "inlier_local": np.flatnonzero(plane["mask"]).astype(np.int64),
    }
