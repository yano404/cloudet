"""Fit planar groups and prepare their fitted entities for the project model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from cloudet.core.constants import FIT_MAX_THRESHOLD_MM
from cloudet.core.mainplane import MainPlaneParams, extract_main_plane
from cloudet.core.multiplane import MultiPlaneParams, bimodality_flag, extract_planes
from cloudet.data.schema import plane_to_json
from cloudet.mark.group_state import Group, thaw


def fit_group_planes(
    cloud: np.ndarray, group: Group, *, multiple: bool, ransac_backend: str, compute_backend: str,
) -> dict:
    """Fit the group's points and retain its measured circles."""
    points = cloud[group.indices]
    if multiple:
        defaults = MultiPlaneParams()
        params = MultiPlaneParams(plane=replace(
            defaults.plane, ransac_backend=ransac_backend, max_threshold_mm=FIT_MAX_THRESHOLD_MM,
            compute_backend=compute_backend,
        ))
        extracted = extract_planes(points, params, clicked=group.clicked, coarse_plane=group.coarse_plane)
    else:
        extracted = [_fit_one_plane(points, group, ransac_backend, compute_backend)]

    fit = thaw(group.fit) if group.fit else {}
    fit["planes"] = [_plane_record(plane, compute_backend) for plane in extracted]
    fit.setdefault("circles", [])
    return fit


def _fit_one_plane(points: np.ndarray, group: Group, ransac_backend: str, compute_backend: str) -> dict:
    params = MainPlaneParams(
        ransac_backend=ransac_backend, max_threshold_mm=FIT_MAX_THRESHOLD_MM,
        compute_backend=compute_backend,
    )
    result = extract_main_plane(points, params, clicked=group.clicked, coarse_plane=group.coarse_plane)
    spread = result.fit.stats_inliers["mad_sigma"]
    return {
        "plane_index": 0,
        "result": result,
        "mask": result.main_mask,
        "n_points": result.n_main,
        "bimodal": bool(bimodality_flag(result.plane.signed_distances(points[result.main_mask]), spread)),
    }


def _plane_record(plane: dict, compute_backend: str) -> dict:
    result = plane["result"]
    return {
        "plane_index": plane["plane_index"],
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
