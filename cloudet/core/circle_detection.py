"""Detect circular height changes in a face's sampled surface."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from cloudet.core.circle_fitting import (
    CircleFeatureFit,
    CircleFeatureParams,
    FaceCloud,
    FeatureFrame,
    fit_circle_feature,
)


def _disc_kernel(radius_cells: float, inner_cells: float = 0.0) -> np.ndarray:
    extent = int(np.ceil(radius_cells))
    y, x = np.mgrid[-extent : extent + 1, -extent : extent + 1]
    radii = np.hypot(x, y)
    return ((radii <= radius_cells) & (radii >= inner_cells)).astype(np.float64)


def detect_circle_features(
    points: np.ndarray | FaceCloud,
    frame: FeatureFrame | None,
    diameter_mm: float,
    params: CircleFeatureParams | None = None,
    *,
    cell_mm: float = 0.5,
    max_cells: int = 4000,
    exclude_uv: np.ndarray | None = None,
    max_candidates: int = 200,
    max_mismatch: float = 0.2,
    min_coverage: float = 0.6,
) -> list[CircleFeatureFit]:
    """Find circular features of diameter ``Φ`` on a face.

    The face is rasterised in u–v; a disc-minus-ring template of the mean
    height marks regions whose height differs from their surroundings by the
    signed threshold. Each peak is refined with :func:`fit_circle_feature`
    and kept when its step classification matches a disc (``max_mismatch``,
    ``min_coverage``). Other quality issues stay in ``warnings`` for review.
    Candidates within R of ``exclude_uv`` (already stored circles) are skipped.
    """
    settings = params or CircleFeatureParams()
    radius = 0.5 * float(diameter_mm)
    if radius <= 0:
        raise ValueError("diameter_mm must be > 0")
    cloud = points if isinstance(points, FaceCloud) else FaceCloud(points, frame, settings.slab_mm)
    uvh = cloud.uvh
    if len(uvh) < 100:
        return []
    seeds = _height_peaks(uvh, radius, settings, cell_mm, max_cells, max_candidates)
    sign = 1.0 if settings.height_mm >= 0 else -1.0
    excluded = None if exclude_uv is None or len(exclude_uv) == 0 else np.asarray(exclude_uv, float).reshape(-1, 2)
    accepted: list[CircleFeatureFit] = []
    for seed in seeds:
        if _near_existing(seed, radius, excluded, accepted):
            continue
        fit = fit_circle_feature(cloud, None, seed, diameter_mm, settings, from_click=True)
        if fit is None or fit.mismatch > max_mismatch or fit.feature_coverage < min_coverage:
            continue
        if fit.feature_height_mm is None or sign * fit.feature_height_mm < 0.5 * abs(settings.height_mm):
            continue
        if _near_existing(fit.center_uv, radius, excluded, accepted):
            continue
        accepted.append(fit)
        if len(accepted) >= max_candidates:
            break
    return accepted


def near_registered_circle(center, centers, radius):
    """Check whether a centre lies within the detection radius of a registered circle."""
    return centers is not None and len(centers) > 0 and np.min(np.hypot(*(centers - center).T)) < radius


def _near_existing(center, radius, excluded, found):
    return near_registered_circle(center, excluded, radius) or any(
        np.hypot(*(fit.center_uv - center)) < radius for fit in found
    )


def _height_peaks(uvh, radius, settings, cell_mm, max_cells, max_candidates):
    """Return seeds where the height step best matches a disc in the mean-height raster."""
    lower = uvh[:, :2].min(axis=0) - settings.ring_outer_ratio * radius
    upper = uvh[:, :2].max(axis=0) + settings.ring_outer_ratio * radius
    cell_size = max(float(cell_mm), float((upper - lower).max()) / max_cells)
    shape = np.maximum(np.ceil((upper - lower) / cell_size).astype(int), 1)
    indices = np.clip(((uvh[:, :2] - lower) / cell_size).astype(int), 0, shape - 1)
    counts = np.zeros(shape)
    height_sums = np.zeros(shape)
    np.add.at(counts, (indices[:, 0], indices[:, 1]), 1.0)
    np.add.at(height_sums, (indices[:, 0], indices[:, 1]), uvh[:, 2])
    occupied = (counts > 0).astype(np.float64)
    heights = np.where(counts > 0, height_sums / np.maximum(counts, 1), 0.0)

    disc = _disc_kernel(settings.inside_ratio * radius / cell_size)
    ring = _disc_kernel(settings.ring_outer_ratio * radius / cell_size, settings.ring_inner_ratio * radius / cell_size)

    def template_sum(raster, kernel):
        return fftconvolve(raster, kernel, mode="same")

    disc_counts = template_sum(occupied, disc)
    ring_counts = template_sum(occupied, ring)
    with np.errstate(invalid="ignore", divide="ignore"):
        disc_heights = template_sum(heights, disc) / disc_counts
        ring_heights = template_sum(heights, ring) / ring_counts
        contrast = (1.0 if settings.height_mm >= 0 else -1.0) * (disc_heights - ring_heights)
    disc_coverage = disc_counts / disc.sum()
    ring_coverage = ring_counts / ring.sum()
    eligible = (
        (disc_coverage > 0.4) & (ring_coverage > 0.4)
        & np.isfinite(contrast) & (contrast > 0.6 * abs(settings.height_mm))
    )
    contrast = np.where(eligible, contrast, -np.inf)
    peak_neighbourhood = max(3, int(round(radius / cell_size)) | 1)
    peaks = eligible & (contrast == maximum_filter(contrast, size=peak_neighbourhood, mode="constant", cval=-np.inf))
    peak_rows, peak_columns = np.nonzero(peaks)
    order = np.argsort(-contrast[peak_rows, peak_columns])[: max_candidates * 2]
    return lower + (np.c_[peak_rows[order], peak_columns[order]] + 0.5) * cell_size
