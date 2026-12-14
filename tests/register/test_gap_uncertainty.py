"""The uncertainty of a reference made from median heights."""

import numpy as np
import pytest

from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.register.face_comparison import GapGrid, GapUncertainty, gap_summary
from cloudet.register.gap_tilt import fit_gap_tilt
from cloudet.register.gap_uncertainty import median_reference_shares


@pytest.mark.parametrize("scales,correlation", [
    ((1, 1, 1), 0),
    ((1, 3, 1), 0),
    ((1, 3, 1), 0.6),
])
def test_reference_sigma_matches_simulation(scales, correlation):
    # Separate heights keep the local ordering under the simulated pose errors.
    """Reference sigma matches simulated pose errors."""
    heights = np.array([[-100.0, 0.0, 100.0], [0.0, 100.0, 0.0], [100.0, -100.0, -100.0]])
    covariance = np.outer(scales, scales) * (np.eye(3) * (1 - correlation) + correlation)
    weights = median_reference_shares(heights).mean(axis=1)
    changes = np.random.default_rng(5).multivariate_normal(np.zeros(3), covariance, 20_000)
    reference = np.median(heights + changes[:, :, None], axis=1).mean(axis=1)
    expected = np.sqrt(weights @ covariance @ weights)
    assert reference.std() == pytest.approx(expected, rel=0.025)


def test_even_median_splits_middle_weight():
    """Even median shares weight between its middle members."""
    heights = np.array([[0.0, np.nan], [1.0, 0.0], [3.0, 2.0], [4.0, np.nan]])
    np.testing.assert_array_equal(median_reference_shares(heights).mean(axis=1), [0, 0.5, 0.5, 0])



@pytest.mark.parametrize("scales, correlation", [
    ((1, 1, 1), 0),
    ((1, 3, 1), 0),
    ((1, 3, 1), 0.6),
])
def test_gap_sigma_matches_median_simulation(scales, correlation):
    """Reported gap sigma follows the simulated median."""
    from cloudet.surfaces.constants import GAP_MIN_POINTS
    from cloudet.register.face_comparison import compare_scans
    from cloudet.surfaces.face_sampling import OverlapFaceSamples

    positions = ["target", "a", "b", "c"]
    heights = np.array([[0, 100, 200], [0, 200, 100], [100, 0, 200], [200, 100, 0]]) * 0.01
    covariance = np.outer(scales, scales) * (np.eye(3) * (1 - correlation) + correlation) * 1e-4
    pose_covariance = np.zeros((18, 18))
    normal_columns = [5, 11, 17]
    pose_covariance[np.ix_(normal_columns, normal_columns)] = covariance
    pose = PoseCovariance(pose_covariance, np.zeros(3), {"a": 0, "b": 6, "c": 12})
    face = OverlapFaceSamples(scan="target", seed=np.zeros(3), origin=np.zeros(3), n=np.array([0., 0., 1.]),
                u=np.array([1., 0., 0.]), v=np.array([0., 1., 0.]), bin_mm=5,
                n_points=3, mad_um=0, beyond=False, bins_i=np.arange(3), bins_j=np.zeros(3, dtype=int),
                h=np.zeros(3), uvh=np.empty((0, 3)), index=np.empty(0, dtype=int))

    perturbations = np.random.default_rng(8).multivariate_normal(np.zeros(3), covariance, 100_000)
    sample_gaps = heights[0] - np.median(heights[1:] + perturbations[:, :, None], axis=1)
    reference_sigma = np.std(np.median(sample_gaps, axis=1))
    seen = {}
    for scan, scan_heights in zip(positions, heights):
        bins = np.c_[(face.bins_i + 0.5) * face.bin_mm,
                     (face.bins_j + 0.5) * face.bin_mm, scan_heights]
        points = np.repeat(bins, GAP_MIN_POINTS, axis=0)
        seen[scan] = (points, np.arange(len(points)), "band", None)
    _, gaps = compare_scans(face, seen, pose=pose)
    assert gaps["target"].summary["sigma_um"] == pytest.approx(reference_sigma * 1000, rel=0.02)


def test_tilt_uses_each_bins_reference():
    left, right = np.array([1., 0., 1., 0.]), np.array([0., 1., 0., 1.])
    covariance = np.zeros((12, 12))
    covariance[5, 5] = covariance[11, 11] = 0.02 ** 2
    pose = PoseCovariance(covariance, np.zeros(3), {"left": 0, "right": 6})
    grid = GapGrid(np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), 5.0,
                   np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))
    summary = gap_summary(np.zeros(4), grid, GapUncertainty(pose, 0.0, 100.0), a="left", b="right",
                          n_points_b=4, coeffs={"fixed": 1., "left": -left, "right": -right})
    assert summary["tilt_sigma_urad"] == pytest.approx(np.sqrt(2) * 4000)


def test_slope_matches_final_retained_bins():
    uv = np.stack(np.meshgrid(np.arange(5.) * 5, np.arange(5.) * 5), axis=-1).reshape(-1, 2)
    random = np.random.default_rng(2)
    heights = uv @ [1e-3, 1e-3] + random.normal(0, 0.007, len(uv))
    heights[[2, 7, 19]] += [0.09, -0.1, 0.08]
    fit = fit_gap_tilt(uv, heights)
    assert fit.kept.sum() == 21
    selected = uv[fit.kept]
    expected = np.linalg.lstsq(np.column_stack((np.ones(len(selected)), selected)), heights[fit.kept], rcond=None)[0]
    assert fit.slopes == pytest.approx(expected[1:])
