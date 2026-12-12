"""Sequential multi-plane extraction from a single pick.

Rough picked regions can contain several planes, including parallel
surfaces only ~0.5 mm apart (visually inseparable when picking).
``extract_planes`` peels them off one at a time:

    extract_main_plane -> record -> remove its inliers -> repeat

To resolve close parallel planes the per-plane thresholds must be
small compared to the plane separation; the defaults here (RANSAC
0.1 mm, ceiling 0.15 mm) resolve >= ~0.4 mm separations with typical scanner
noise. A plane straddling two real surfaces reveals itself by a bimodal
signed-residual distribution -- reported via the ``bimodal`` flag.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from cloudet.core.mainplane import MainPlaneParams, MainPlaneResult, extract_main_plane

__all__ = ["MultiPlaneParams", "extract_planes", "bimodality_flag"]


@dataclass(frozen=True)
class MultiPlaneParams:
    """Units: mm. ``plane`` holds the per-plane extraction parameters
    (deliberately tighter than the single-plane defaults so that close
    parallel surfaces are resolved instead of merged)."""

    plane: MainPlaneParams = MainPlaneParams(
        ransac_threshold_mm=0.1,
        max_threshold_mm=0.15,
    )
    max_planes: int = 5
    min_plane_points: int = 5_000
    min_remaining_fraction: float = 0.02  # stop when the rest is this small
    accept_suspect: bool = True  # suspect planes are recorded (flagged), fail stops


def bimodality_flag(signed_residuals: np.ndarray, mad_sigma: float) -> bool:
    """Crude bimodality check: is there a second mode beyond 3*sigma?

    Detects a straddled pair of surfaces: the histogram of signed
    residuals then shows two peaks instead of one centred at zero.
    """
    r = signed_residuals
    if len(r) < 1000 or mad_sigma <= 0:
        return False
    hist, edges = np.histogram(r, bins=81, range=(-6 * mad_sigma, 6 * mad_sigma))
    if hist.max() == 0:
        return False
    peak = int(np.argmax(hist))
    # look for a second local maximum at least 2 sigma away and >30% of the main peak
    away = np.abs(0.5 * (edges[:-1] + edges[1:]) - 0.5 * (edges[peak] + edges[peak + 1]))
    candidates = np.flatnonzero((away > 2 * mad_sigma) & (hist > 0.3 * hist.max()))
    for c in candidates:
        lo, hi = max(c - 2, 0), min(c + 3, len(hist))
        if hist[c] == hist[lo:hi].max() and hist[c] >= hist[max(c - 3, 0):c + 1].min() + 0:
            return True
    return False


def extract_planes(
    points: np.ndarray,
    params: MultiPlaneParams = MultiPlaneParams(),
    clicked: np.ndarray | None = None,
    coarse_plane: np.ndarray | None = None,
) -> list[dict]:
    """Extract all planes from a pick, dominant first.

    Returns a list of dicts, one per plane, each with keys:
    ``result`` (MainPlaneResult), ``mask`` (bool mask on
    the input points), ``n_points``, ``bimodal``.
    The picker click is only used to anchor the first plane.
    """
    points = np.asarray(points, dtype=np.float64)
    point_count = len(points)
    remaining = np.ones(point_count, dtype=bool)
    planes: list[dict] = []
    plane_params = params.plane
    if plane_params.min_points > params.min_plane_points:
        plane_params = replace(plane_params, min_points=params.min_plane_points)

    for _ in range(params.max_planes):
        remaining_count = int(np.count_nonzero(remaining))
        if remaining_count < max(params.min_plane_points, 3):
            break
        if remaining_count < params.min_remaining_fraction * point_count:
            break
        try:
            result = extract_main_plane(
                points[remaining],
                params=plane_params,
                clicked=clicked if not planes else None,
                coarse_plane=coarse_plane if not planes else None,
            )
        except ValueError:
            break

        if result.n_main < params.min_plane_points or (result.status == "fail" and planes):
            break
        plane = _plane_record(points, remaining, result)
        planes.append(plane)
        if result.status == "fail":
            break
        remaining &= ~plane["mask"]

    return planes


def _plane_record(points, remaining, result: MainPlaneResult) -> dict:
    """Map the fitted plane's mask back to the original points."""
    mask = np.zeros(len(points), dtype=bool)
    mask[np.flatnonzero(remaining)] = result.main_mask
    residuals = result.plane.signed_distances(points[mask])
    bimodal = bimodality_flag(residuals, result.fit.stats_inliers["mad_sigma"])
    return {
        "result": result,
        "mask": mask,
        "n_points": int(np.count_nonzero(mask)),
        "bimodal": bool(bimodal),
    }


def plane_region_rows(indices, mask):
    """Select original cloud indices and the corresponding rows within a pick."""
    rows = np.flatnonzero(mask)
    return indices[rows], rows
