"""Weights for the pose uncertainty of gaps to a median reference."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from cloudet.core.pose_uncertainty import scan_block
from cloudet.register.constants import REVIEW_POSE_SAMPLE_POWER, REVIEW_POSE_SAMPLE_SEED, REVIEW_SAMPLE_BATCH_VALUES


def _median_members(heights):
    counts = np.isfinite(heights).sum(axis=0)
    ranked = np.sort(heights, axis=0)
    columns = np.arange(heights.shape[1])
    lower = ranked[(counts - 1) // 2, columns]
    upper = ranked[counts // 2, columns]
    return np.stack((heights == lower, heights == upper))


@dataclass(frozen=True)
class MedianPoseWeights:
    """Keep the two median ranks as integer counts until shared poses are combined."""

    terms: dict[str, np.ndarray]
    totals: np.ndarray

    def fractions(self, counts, selected=slice(None)):
        """Turn the combined counts into per-bin derivatives of the median gap."""
        return (counts / self.totals[:, selected]).mean(axis=0)


def median_comparison_weights(heights, target, references):
    """Return separate weights for independent scan errors and shared poses."""
    members = _median_members(heights)
    totals = members.sum(axis=1)
    shares = (members / totals[:, None, :]).mean(axis=0)
    independent = {target: 1.0, **{scan: -share for scan, share in zip(references, shares)}}
    terms = {target: totals, **{scan: -members[:, index].astype(int) for index, scan in enumerate(references)
                               if members[:, index].any()}}
    return independent, MedianPoseWeights(terms, totals)



class MedianGapSampler:
    """Use sampled, correlated pose errors in the same median-of-medians gap."""

    def __init__(self, face, pose, scans, heights):
        self.heights = heights
        self.bin_u = (face.bins_i + 0.5) * face.bin_mm
        self.bin_v = (face.bins_j + 0.5) * face.bin_mm
        finite = np.isfinite(heights)
        shared = finite & (finite.sum(axis=0) > 1)
        active = np.flatnonzero(shared.any(axis=1))
        self.coefficients = np.zeros((2 ** REVIEW_POSE_SAMPLE_POWER, len(scans), 3))
        self.pair_sigmas = {}
        if len(active):
            sampled_scans = [scans[index] for index in active]
            self.coefficients[:, active] = self._sample_coefficients(face, pose, sampled_scans)

    @staticmethod
    def _sample_coefficients(face, pose, scans):
        # The normal displacement in a face bin is affine in its u and v.
        jacobian = np.vstack((
            np.r_[np.cross(face.origin - pose.origin, face.n), face.n],
            np.r_[np.cross(face.u, face.n), np.zeros(3)],
            np.r_[np.cross(face.v, face.n), np.zeros(3)],
        ))
        covariance = np.block([
            [jacobian @ scan_block(pose, scan_a, scan_b) @ jacobian.T for scan_b in scans]
            for scan_a in scans
        ])
        values, axes = np.linalg.eigh((covariance + covariance.T) * 0.5)
        positive = values > np.spacing(max(values[-1], 0.0)) * len(values)
        count = 2 ** REVIEW_POSE_SAMPLE_POWER
        if not np.any(positive):
            return np.zeros((count, len(scans), 3))
        components = axes[:, positive] * np.sqrt(values[positive])
        uniform = qmc.Sobol(d=components.shape[1], scramble=True, seed=REVIEW_POSE_SAMPLE_SEED)
        samples = uniform.random_base2(REVIEW_POSE_SAMPLE_POWER)
        epsilon = np.finfo(float).eps
        standard = ndtri(np.clip(samples, epsilon, 1 - epsilon))
        return (standard @ components.T).reshape(count, len(scans), 3)

    def sigma_mm(self, target, references):
        """Spread of the gap after perturbing the contributing scans together."""
        if len(references) != 1:
            return self._sigma_mm(target, references)
        pair = tuple(sorted((target, references[0])))
        if pair not in self.pair_sigmas:
            self.pair_sigmas[pair] = self._sigma_mm(target, references)
        return self.pair_sigmas[pair]

    def _sigma_mm(self, target, references):
        if not references:
            return 0.0
        heights = self.heights
        supported = np.isfinite(heights[target]) & np.any(np.isfinite(heights[references]), axis=0)
        if not np.any(supported):
            return 0.0
        indices = [target, *references]
        nominal = heights[indices][:, supported]
        if len(references) == 1 and np.array_equal(self.coefficients[:, target], self.coefficients[:, references[0]]):
            return 0.0
        reference_counts = np.count_nonzero(np.isfinite(nominal[1:]), axis=0)
        middle_rows = np.stack(((reference_counts - 1) // 2, reference_counts // 2))[None, :, :]
        original_reference = np.nanmedian(nominal[1:], axis=0)
        original_gap = float(np.median(nominal[0] - original_reference))
        u, v = self.bin_u[supported], self.bin_v[supported]
        count = len(self.coefficients)
        batch_size = max(1, REVIEW_SAMPLE_BATCH_VALUES // nominal.size)
        medians = np.empty(count)
        for start in range(0, count, batch_size):
            coefficients = self.coefficients[start:start + batch_size, indices]
            shifted = (nominal + coefficients[:, :, 0, None] +
                       coefficients[:, :, 1, None] * u + coefficients[:, :, 2, None] * v)
            if len(references) == 1:
                reference = shifted[:, 1]
            else:
                # Missing heights sort after the finite ones, so only the precomputed middle rows are needed.
                ordered = np.sort(shifted[:, 1:], axis=1)
                reference = np.take_along_axis(ordered, middle_rows, axis=1).mean(axis=1)
            medians[start:start + len(shifted)] = np.median(shifted[:, 0] - reference, axis=1) - original_gap
        return float(np.std(medians, ddof=1))
