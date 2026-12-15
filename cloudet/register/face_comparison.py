"""Compare scan heights against the median and against each other."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from cloudet.core.constants import GAUSSIAN_MAD_SCALE
from cloudet.core.plane_uncertainty import gap_height_sigmas
from cloudet.core.pose_uncertainty import PoseCovariance, scan_block
from cloudet.core.surface_sections import bin_spread
from cloudet.register.constants import FEW_BINS
from cloudet.register.face_descriptions import words
from cloudet.register.gap_tilt import fit_gap_tilt, gap_tilt_sigmas
from cloudet.register.gap_uncertainty import MedianGapSampler, median_reference_shares
from cloudet.surfaces.face_sampling import OverlapFaceSamples, region_size, scan_heights


def _combined_pose_covariance(pose: PoseCovariance, scan_weights: dict) -> np.ndarray:
    """The 6 × 6 pose covariance of Σ c_s · (scan s's twist): Σ_s Σ_t c_s c_t C[s, t] (cross blocks included)."""
    covariance = np.zeros((6, 6))
    for scan, weight in scan_weights.items():
        for other_scan, other_weight in scan_weights.items():
            if weight and other_weight:
                covariance += weight * other_weight * scan_block(pose, scan, other_scan, include_cross=True)
    return covariance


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
    scan_weights = {b: 1.0, a: -1.0} if coeffs is None else dict(coeffs)
    mean_scan_weights = {scan: float(np.mean(weights)) for scan, weights in scan_weights.items()}
    coefficient_norm = float(sum(weight ** 2 for weight in mean_scan_weights.values()))
    origin, normal, u, v = (np.asarray(axis, dtype=np.float64) for axis in (grid.origin, grid.normal, grid.u, grid.v))
    supported = np.isfinite(d)
    bin_count = int(supported.sum())
    summary = {"n_bins": bin_count, "few_bins": bin_count < FEW_BINS}
    if not bin_count:
        summary["note"] = "this scan does not see this face" if not n_points_b else "no bin has enough points of both"
        return summary
    offsets_mm = d[supported]
    median_mm = float(np.median(offsets_mm))
    spread_mm = GAUSSIAN_MAD_SCALE * float(np.median(np.abs(offsets_mm - median_mm)))
    summary.update(median_um=median_mm * 1e3, spread_um=spread_mm * 1e3)
    centres_u = (grid.bins_i[supported] + 0.5) * grid.bin_mm
    centres_v = (grid.bins_j[supported] + 0.5) * grid.bin_mm
    tilt = fit_gap_tilt(np.column_stack((centres_u, centres_v)), offsets_mm)
    if tilt is not None:
        tilt_u, tilt_v = tilt.slopes * 1e6
        summary.update(tilt_u_urad=float(tilt_u), tilt_v_urad=float(tilt_v),
                       tilt_urad=float(np.hypot(tilt_u, tilt_v)), tilt_bins=int(tilt.kept.sum()))
    centre = origin + centres_u.mean() * u + centres_v.mean() * v
    summary["centre"] = centre.tolist()
    if (pose := uncertainty.pose) is not None:
        jacobian = np.r_[np.cross(centre - pose.origin, normal), normal]
        covariance = _combined_pose_covariance(pose, mean_scan_weights)
        summary.update(gap_height_sigmas(jacobian, covariance, coefficient_norm, uncertainty.surface_sigma_mm))
        if tilt is not None:
            summary.update(gap_tilt_sigmas(tilt, grid, uncertainty, scan_weights))
        if median_sigma_mm is not None:
            summary["sigma_um"] = median_sigma_mm * 1e3
            summary["sigma_with_surface_um"] = float(np.hypot(median_sigma_mm, np.sqrt(coefficient_norm) *
                                                            uncertainty.surface_sigma_mm)) * 1e3

    return summary


def compare_scans(face: OverlapFaceSamples, seen: dict, *, pose=None, face_gap_surface_sigma_mm: float = 0.05, face_gap_block_mm: float = 100.0):
    """Every scan against the others. ``seen``: {scan: (its points on the face (u, v, h), their
    vertex numbers, "pick" | "band", its pick's mad µm or None)}. Per scan s: h_s per bin; d_s(bin) =
    h_s − the median of the other scans' h in that bin (where at least one other has one); its summary
    (:func:`gap_summary`: the median of d_s, its bins, spread, tilt; the predicted 1σ from the pose
    covariance of s and the others as d_s combines them, including surface error; and |median| / that 1σ), and the
    one-to-one gaps to each other scan (``summary["pairs"]``: h_s − h_t in their common bins).
    Returns (the face with h the median of every scan's h per bin, {scan: Gap})."""
    scan_order = list(seen)
    heights = (np.vstack([scan_heights(face, seen[scan][0]) for scan in scan_order])
               if scan_order else np.zeros((0, len(face.bins_i))))
    measured_bins = np.isfinite(heights)
    sampler = MedianGapSampler(face, pose, scan_order, heights) if pose is not None else None
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins no scan (or no other scan) has a value: nan
        consensus = (np.nanmedian(np.where(measured_bins, heights, np.nan), axis=0)
                     if scan_order else np.full(len(face.bins_i), np.nan))
    grid = GapGrid(face.bins_i, face.bins_j, face.bin_mm, face.origin, face.n, face.u, face.v)
    uncertainty = GapUncertainty(pose, face_gap_surface_sigma_mm, face_gap_block_mm)
    gaps = {}
    for index, scan in enumerate(scan_order):
        reference_indices = [other for other in range(len(scan_order)) if other != index]
        difference, weights = _difference_from_consensus(index, reference_indices, scan_order, heights, measured_bins)
        local_points, vertex_indices, source, pick_mad_um = seen[scan]
        median_sigma = (sampler.sigma_mm(index, reference_indices)
                        if sampler is not None and np.isfinite(difference).any() else None)
        summary = gap_summary(
            difference, grid, uncertainty, a=scan, b=scan, n_points_b=len(local_points),
            coeffs=weights, median_sigma_mm=median_sigma,
        )
        _describe_gap(summary, face, scan, local_points, source, pick_mad_um)
        summary["pairs"] = _pair_summaries(
            index, reference_indices, heights, scan_order, grid, uncertainty, len(local_points), sampler,
        )
        gaps[scan] = Gap(scan, heights[index], difference, local_points, vertex_indices, summary)
    return replace(face, h=consensus), gaps


def _difference_from_consensus(index, references, scan_order, heights, measured_bins):
    """Find how far the scan is from the other scans' median in each bin."""
    difference = np.full(heights.shape[1], np.nan)
    weights = {scan_order[index]: 1.0}
    if references:
        reference_heights = np.where(measured_bins[references], heights[references], np.nan)
        reference_counts = measured_bins[references].sum(axis=0)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reference_median = np.nanmedian(reference_heights, axis=0)
        comparable_bins = measured_bins[index] & (reference_counts > 0)
        difference[comparable_bins] = heights[index, comparable_bins] - reference_median[comparable_bins]
        if comparable_bins.any():
            shares = median_reference_shares(reference_heights[:, comparable_bins])
            weights.update((scan_order[other], -share) for other, share in zip(references, shares))
    return difference, weights


def _describe_gap(summary, face, scan, local_points, source, pick_mad_um):
    """Add the interpretation of the offset and where the points came from."""
    if face.surface != "plane":
        for key in [key for key in summary if key.startswith("tilt_")]:
            del summary[key]
    if "median_um" in summary:
        summary["words"] = words(summary["median_um"], face.surface)
        if summary.get("sigma_with_surface_um"):
            summary["times_sigma"] = abs(summary["median_um"]) / summary["sigma_with_surface_um"]
    summary["n_points"] = int(len(local_points))
    summary["points"] = source
    if source == "pick":
        summary["region"] = region_size(face, scan, len(local_points), pick_mad_um)


def _pair_summaries(index, references, heights, scan_order, grid, uncertainty, point_count, sampler):
    """Compare each pair over the bins both of its scans measured."""
    pairs = {}
    for reference_index in references:
        reference_scan = scan_order[reference_index]
        difference = heights[index] - heights[reference_index]
        if np.isfinite(difference).any():
            sigma = sampler.sigma_mm(index, [reference_index]) if sampler is not None else None
            summary = gap_summary(difference, grid, uncertainty, a=reference_scan, b=scan_order[index],
                                  n_points_b=point_count, median_sigma_mm=sigma)
            pairs[reference_scan] = {key: summary[key] for key in
                                     ("median_um", "n_bins", "sigma_um", "sigma_with_surface_um", "few_bins")
                                     if key in summary}
    return pairs


def spread_per_bin(gaps) -> np.ndarray:
    """Find the spread of the scans’ heights in each bin."""
    return bin_spread(gap.h for gap in gaps)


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
        """Mark bins where the difference from the other scans is defined."""
        return np.isfinite(self.d)
