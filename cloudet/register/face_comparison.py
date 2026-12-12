"""Compare scan heights against the median and against each other."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
import numpy as np
from cloudet.register.constants import FEW_BINS
from cloudet.core.plane_uncertainty import gap_fit_uncertainty
from cloudet.core.pose_uncertainty import PoseCovariance, scan_block
from cloudet.register.face_descriptions import words
from cloudet.register.gap_uncertainty import MedianGapSampler, median_reference_weights
from cloudet.register.face_sampling import (Face, region_size, scan_heights)


def _combination(pose: PoseCovariance, coeffs: dict) -> np.ndarray:
    """The 6 × 6 pose covariance of Σ c_s · (scan s's twist): Σ_s Σ_t c_s c_t C[s, t] (cross blocks included)."""
    Q = np.zeros((6, 6))
    for s, cs in coeffs.items():
        for t, ct in coeffs.items():
            if cs and ct:
                Q += cs * ct * scan_block(pose, s, t, include_cross=True)
    return Q


@dataclass(frozen=True)
class GapGrid:
    """Describe the face bins and their coordinate frame."""

    bins_i: np.ndarray
    bins_j: np.ndarray
    bin_mm: float
    origin: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray


@dataclass(frozen=True)
class GapUncertainty:
    """Use the pose covariance and correlated surface error for the comparison."""

    pose: PoseCovariance | None
    surface_sigma_mm: float
    block_mm: float


def gap_summary(d: np.ndarray, grid: GapGrid, uncertainty: GapUncertainty, *,
                a: str, b: str, n_points_b: int, coeffs: dict | None = None,
                median_sigma_mm: float | None = None) -> dict:
    """Summarize the supported bin differences, their tilt and their uncertainty.

    The coefficients describe a linear combination of scan heights. If omitted,
    the difference is the height of b minus the height of a.
    """
    coeffs = {b: 1.0, a: -1.0} if coeffs is None else dict(coeffs)
    c2 = float(sum(c * c for c in coeffs.values()))
    origin, n, u, v = (np.asarray(x, dtype=np.float64) for x in (grid.origin, grid.normal, grid.u, grid.v))
    has = np.isfinite(d)
    out: dict = {"n_bins": int(has.sum()), "few_bins": bool(has.sum() < FEW_BINS)}
    if not has.any():
        out["note"] = "this scan does not see this face" if not n_points_b else "no bin has enough points of both"
        return out
    dd = d[has]
    med = float(np.median(dd))
    out.update(median_um=med * 1e3, spread_um=1.4826 * float(np.median(np.abs(dd - med))) * 1e3)
    cu = (grid.bins_i[has] + 0.5) * grid.bin_mm
    cv = (grid.bins_j[has] + 0.5) * grid.bin_mm
    X = np.c_[np.ones(len(dd)), cu - cu.mean(), cv - cv.mean()]
    use = np.ones(len(dd), dtype=bool)
    if len(dd) >= 3 and np.linalg.matrix_rank(X) == 3:
        for _ in range(3):  # robust: bins off the fitted plane by > 3 × 1.4826 MAD are left out
            coef = np.linalg.lstsq(X[use], dd[use], rcond=None)[0]
            res = dd - X @ coef
            mad = 1.4826 * float(np.median(np.abs(res[use] - np.median(res[use]))))
            new = np.abs(res) <= max(3.0 * mad, 1e-6)
            if new.sum() < 3 or np.linalg.matrix_rank(X[new]) < 3 or (new == use).all():
                break
            use = new
        out.update(tilt_u_urad=float(coef[1]) * 1e6, tilt_v_urad=float(coef[2]) * 1e6,
                   tilt_urad=float(np.hypot(coef[1], coef[2])) * 1e6, tilt_bins=int(use.sum()))
    centre = origin + cu.mean() * u + cv.mean() * v
    out["centre"] = centre.tolist()
    if (pose := uncertainty.pose) is not None:
        jc = np.r_[np.cross(centre - pose.origin, n), n]
        Q = _combination(pose, coeffs)
        out.update(gap_fit_uncertainty(jc, Q, c2, uncertainty.surface_sigma_mm, uncertainty.block_mm,
                                      X, use, cu, cv, origin, u, v, pose.origin, n, "tilt_urad" in out))
        if median_sigma_mm is not None:
            out["sigma_um"] = median_sigma_mm * 1e3
            out["sigma_with_surface_um"] = float(np.hypot(median_sigma_mm, np.sqrt(c2) * uncertainty.surface_sigma_mm)) * 1e3
    return out


def compare_scans(face: Face, seen: dict, *, pose=None, face_gap_surface_sigma_mm: float = 0.05, face_gap_block_mm: float = 100.0):
    """Every scan against the others. ``seen``: {scan: (its points on the face (u, v, h), their
    vertex numbers, "pick" | "band", its pick's mad µm or None)}. Per scan s: h_s per bin; d_s(bin) =
    h_s − the median of the other scans' h in that bin (where at least one other has one); its summary
    (:func:`gap_summary`: the median of d_s, its bins, spread, tilt; the predicted 1σ from the pose
    covariance of s and the others as d_s combines them, including surface error; and |median| / that 1σ), and the
    one-to-one gaps to each other scan (``summary["pairs"]``: h_s − h_t in their common bins).
    Returns (the face with h the median of every scan's h per bin, {scan: Gap})."""
    H = {sid: scan_heights(face, uvh) for sid, (uvh, _idx, _k, _m) in seen.items()}
    order = list(H)
    M = np.vstack([H[s] for s in order]) if order else np.zeros((0, len(face.bins_i)))
    valid = np.isfinite(M)
    sampler = MedianGapSampler(face, pose, order, M) if pose is not None else None
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins no scan (or no other scan) has a value: nan
        consensus = np.nanmedian(np.where(valid, M, np.nan), axis=0) if len(order) else np.full(len(face.bins_i), np.nan)
    grid = GapGrid(face.bins_i, face.bins_j, face.bin_mm, face.origin, face.n, face.u, face.v)
    uncertainty = GapUncertainty(pose, face_gap_surface_sigma_mm, face_gap_block_mm)
    gaps = {}
    for index, scan in enumerate(order):
        others = [other for other in range(len(order)) if other != index]
        difference, weights = _difference_from_consensus(H[scan], scan, index, others, order, M, valid)
        uvh, indices, kind, mad = seen[scan]
        median_sigma = sampler.sigma_mm(index, others) if sampler is not None and np.isfinite(difference).any() else None
        summary = gap_summary(difference, grid, uncertainty, a=scan, b=scan, n_points_b=len(uvh),
                              coeffs=weights, median_sigma_mm=median_sigma)
        _describe_gap(summary, face, scan, uvh, kind, mad)
        summary["pairs"] = _pair_summaries(index, others, H, order, grid, uncertainty, len(uvh), sampler)
        gaps[scan] = Gap(scan, H[scan], difference, uvh, indices, summary)
    return replace(face, h=consensus), gaps


def _difference_from_consensus(heights, scan, index, others, order, matrix, valid):
    """Find how far the scan is from the other scans' median in each bin."""
    difference = np.full(len(heights), np.nan)
    weights = {scan: 1.0}
    if others:
        nearby = np.where(valid[others], matrix[others], np.nan)
        supported = valid[others].sum(axis=0)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(nearby, axis=0)
        has = valid[index] & (supported > 0)
        difference[has] = heights[has] - median[has]
        if has.any():
            shares = median_reference_weights(nearby[:, has])
            weights.update((order[other], -float(share)) for other, share in zip(others, shares))
    return difference, weights


def _describe_gap(summary, face, scan, uvh, kind, mad):
    """Add the interpretation of the offset and where the points came from."""
    if face.surface != "plane":
        for key in [key for key in summary if key.startswith("tilt_")]:
            del summary[key]
    if "median_um" in summary:
        summary["words"] = words(summary["median_um"], face.surface)
        if summary.get("sigma_with_surface_um"):
            summary["times_sigma"] = abs(summary["median_um"]) / summary["sigma_with_surface_um"]
    summary["n_points"] = int(len(uvh))
    summary["points"] = kind
    if kind == "pick":
        summary["region"] = region_size(face, scan, len(uvh), mad)


def _pair_summaries(index, others, heights, order, grid, uncertainty, n_points, sampler):
    """Compare each pair over the bins both of its scans measured."""
    pairs = {}
    for other in others:
        scan = order[other]
        difference = heights[order[index]] - heights[scan]
        if np.isfinite(difference).any():
            sigma = sampler.sigma_mm(index, [other]) if sampler is not None else None
            summary = gap_summary(difference, grid, uncertainty, a=scan, b=order[index],
                                  n_points_b=n_points, median_sigma_mm=sigma)
            pairs[scan] = {key: summary[key] for key in
                           ("median_um", "n_bins", "sigma_um", "sigma_with_surface_um", "few_bins")
                           if key in summary}
    return pairs


def spread_per_bin(gaps) -> np.ndarray:
    """Per range bin, how far the scans' heights there lie apart: max − min of h over the scans with a
    value (nan where fewer than two have one)."""
    gaps = list(gaps)
    if not gaps:
        return np.zeros(0)
    M = np.vstack([g.h for g in gaps])
    ok = np.isfinite(M)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins no scan (or no other scan) has a value: nan
        hi = np.nanmax(np.where(ok, M, np.nan), axis=0)
        lo = np.nanmin(np.where(ok, M, np.nan), axis=0)
    out = hi - lo
    out[ok.sum(axis=0) < 2] = np.nan
    return out


@dataclass(frozen=True)
class Gap:
    """One scan on the face: its heights per bin, d against the other scans, the points drawn."""

    scan: str
    h: np.ndarray  # h_s per range bin (mm; nan without a value)
    d: np.ndarray  # h_s − h_S (mm; nan where either has none)
    uvh: np.ndarray  # the scan's points used: u, v, h (mm)
    index: np.ndarray  # their vertex numbers in the scan's source cloud (the acquisition order)
    summary: dict = field(default_factory=dict)

    @property
    def has(self) -> np.ndarray:
        return np.isfinite(self.d)
