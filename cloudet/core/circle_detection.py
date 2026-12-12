"""Circular detection."""

from __future__ import annotations

import numpy as np
from cloudet.core.circle_fitting import (
    CircleFeatureFit,
    CircleFeatureParams,
    FaceCloud,
    FeatureFrame,
    fit_circle_feature,
)


def _disc_kernel(radius_cells: float, inner_cells: float = 0.0) -> np.ndarray:
    n = int(np.ceil(radius_cells))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    r = np.hypot(x, y)
    return ((r <= radius_cells) & (r >= inner_cells)).astype(np.float64)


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
    p = params or CircleFeatureParams()
    R = 0.5 * float(diameter_mm)
    if R <= 0:
        raise ValueError("diameter_mm must be > 0")
    cloud = points if isinstance(points, FaceCloud) else FaceCloud(points, frame, p.slab_mm)
    uvh = cloud.uvh
    if len(uvh) < 100:
        return []
    seeds = _height_peaks(uvh, R, p, cell_mm, max_cells, max_candidates)
    sign = 1.0 if p.height_mm >= 0 else -1.0
    excluded = None if exclude_uv is None or len(exclude_uv) == 0 else np.asarray(exclude_uv, float).reshape(-1, 2)
    found: list[CircleFeatureFit] = []
    for seed in seeds:
        if _near_existing(seed, R, excluded, found):
            continue
        fit = fit_circle_feature(cloud, None, seed, diameter_mm, p, from_click=True)
        if fit is None or fit.mismatch > max_mismatch or fit.feature_coverage < min_coverage:
            continue
        if fit.feature_height_mm is None or sign * fit.feature_height_mm < 0.5 * abs(p.height_mm):
            continue
        if _near_existing(fit.center_uv, R, excluded, found):
            continue
        found.append(fit)
        if len(found) >= max_candidates:
            break
    return found


def near_registered_circle(center, centers, radius):
    """Check whether a centre lies within the detection radius of a registered circle."""
    return centers is not None and len(centers) > 0 and np.min(np.hypot(*(centers - center).T)) < radius


def _near_existing(center, radius, excluded, found):
    return near_registered_circle(center, excluded, radius) or any(
        np.hypot(*(fit.center_uv - center)) < radius for fit in found
    )


def _height_peaks(uvh, R, p, cell_mm, max_cells, max_candidates):
    """Return seeds where the height step best matches a disc in the mean-height raster."""
    from scipy.ndimage import maximum_filter
    from scipy.signal import fftconvolve

    lo = uvh[:, :2].min(axis=0) - p.ring_outer_ratio * R
    hi = uvh[:, :2].max(axis=0) + p.ring_outer_ratio * R
    cell = max(float(cell_mm), float((hi - lo).max()) / max_cells)
    nb = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    ij = np.clip(((uvh[:, :2] - lo) / cell).astype(int), 0, nb - 1)
    cnt = np.zeros(nb)
    sm = np.zeros(nb)
    np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1.0)
    np.add.at(sm, (ij[:, 0], ij[:, 1]), uvh[:, 2])
    valid = (cnt > 0).astype(np.float64)
    H = np.where(cnt > 0, sm / np.maximum(cnt, 1), 0.0)

    k_in = _disc_kernel(p.inside_ratio * R / cell)
    k_ring = _disc_kernel(p.ring_outer_ratio * R / cell, p.ring_inner_ratio * R / cell)

    def conv(a, k):
        return fftconvolve(a, k, mode="same")

    n_in = conv(valid, k_in)
    n_ring = conv(valid, k_ring)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_in = conv(H, k_in) / n_in
        m_ring = conv(H, k_ring) / n_ring
        D = (1.0 if p.height_mm >= 0 else -1.0) * (m_in - m_ring)
    fill_in = n_in / k_in.sum()
    fill_ring = n_ring / k_ring.sum()
    ok = (fill_in > 0.4) & (fill_ring > 0.4) & np.isfinite(D) & (D > 0.6 * abs(p.height_mm))
    D = np.where(ok, D, -np.inf)
    size = max(3, int(round(R / cell)) | 1)
    peaks = ok & (D == maximum_filter(D, size=size, mode="constant", cval=-np.inf))
    pi, pj = np.nonzero(peaks)
    order = np.argsort(-D[pi, pj])[: max_candidates * 2]
    return lo + (np.c_[pi[order], pj[order]] + 0.5) * cell
