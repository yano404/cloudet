"""The uncertainty of a reference made from median heights."""

import numpy as np
import pytest

from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.register import face_comparison
from cloudet.register.face_comparison import GapGrid, GapUncertainty, compare_scans, gap_summary
from cloudet.register.gap_tilt import fit_gap_tilt
from cloudet.register.gap_uncertainty import median_comparison_weights
from cloudet.surfaces.constants import GAP_MIN_POINTS
from cloudet.surfaces.face_sampling import OverlapFaceSamples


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
    references = ("a", "b", "c")
    coefficients, _ = median_comparison_weights(heights, "target", references)
    weights = -np.array([coefficients[scan] for scan in references]).mean(axis=1)
    changes = np.random.default_rng(5).multivariate_normal(np.zeros(3), covariance, 20_000)
    reference = np.median(heights + changes[:, :, None], axis=1).mean(axis=1)
    expected = np.sqrt(weights @ covariance @ weights)
    assert reference.std() == pytest.approx(expected, rel=0.025)


def test_even_median_splits_middle_weight():
    """Even median shares weight between its middle members."""
    heights = np.array([[0.0, np.nan], [1.0, 0.0], [3.0, 2.0], [4.0, np.nan]])
    references = ("a", "b", "c", "d")
    coefficients, _ = median_comparison_weights(heights, "target", references)
    np.testing.assert_array_equal(-np.array([coefficients[scan] for scan in references]).mean(axis=1),
                                  [0, 0.5, 0.5, 0])



@pytest.mark.parametrize("scales, correlation", [
    ((1, 1, 1), 0),
    ((1, 3, 1), 0),
    ((1, 3, 1), 0.6),
])
def test_gap_sigma_matches_median_simulation(scales, correlation):
    """Reported gap sigma follows the simulated median."""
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


@pytest.mark.parametrize("references", [("b", "c"), ("c", "b")])
def test_near_cancelled_tilt_has_no_order(references):
    step = 2.0 ** -26
    loadings = np.array([1., 1 - 3 * step, 1 + 4 * step])
    covariance = np.zeros((18, 18))
    covariance[np.ix_([0, 6, 12], [0, 6, 12])] = np.outer(loadings, loadings)
    pose = PoseCovariance(covariance, np.zeros(3), {"a": 0, "b": 6, "c": 12})
    face = OverlapFaceSamples(
        scan="a", seed=np.zeros(3), origin=np.zeros(3), n=np.array([0., 0., 1.]),
        u=np.array([1., 0., 0.]), v=np.array([0., 1., 0.]), bin_mm=100., n_points=4,
        mad_um=0., beyond=False, bins_i=np.array([0, 0, 1, 1]), bins_j=np.array([0, 1, 0, 1]),
        h=np.zeros(4), uvh=np.empty((0, 3)), index=np.empty(0, dtype=int),
    )
    uv = np.column_stack(((face.bins_i + 0.5) * face.bin_mm, (face.bins_j + 0.5) * face.bin_mm))
    seen = {}
    for scan in ("a", *references):
        points = np.repeat(np.column_stack((uv, np.full(4, 0.01 if scan == "a" else 0.0))),
                           GAP_MIN_POINTS, axis=0)
        seen[scan] = (points, np.arange(len(points)), "band", None)

    _, compared = compare_scans(face, seen, pose=pose)
    grid = GapGrid(face.bins_i, face.bins_j, face.bin_mm, face.origin, face.n, face.u, face.v)
    weights = {"a": 1., **dict.fromkeys(references, -0.5)}
    analytical = gap_summary(compared["a"].d, grid, GapUncertainty(pose, 0.05, 100.),
                            a="a", b="a", n_points_b=len(seen["a"][0]), coeffs=weights)

    assert analytical["sigma_um"] == pytest.approx(50 * step * 1000, rel=1e-12)
    assert compared["a"].summary["tilt_sigma_urad"] == pytest.approx(step * 1e6 / 2, rel=1e-12)
    assert compared["a"].summary["sigma_um"] == pytest.approx(50 * step * 1000, rel=0.02)


def test_comparison_respects_shared_pose():
    covariance = np.eye(6) / 64.0
    pose = PoseCovariance(covariance, np.zeros(3), {"same_a": 0, "same_b": 0}, fixed_scans=frozenset({"fixed"}))
    grid = GapGrid(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), 5.0,
                   np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))
    uncertainty = GapUncertainty(pose, 0.0, 100.0)

    identical_pose = gap_summary(np.zeros(4), grid, uncertainty, a="same_a", b="same_b", n_points_b=4)
    fixed_reference = gap_summary(np.zeros(4), grid, uncertainty, a="fixed", b="same_b", n_points_b=4)

    assert identical_pose["sigma_um"] == 0.0
    assert identical_pose["tilt_sigma_urad"] == 0.0
    assert fixed_reference["sigma_um"] == pytest.approx(np.sqrt(5.0 ** 2 + 5.0 ** 2 + 1) * 125.0)
    assert fixed_reference["tilt_sigma_urad"] == pytest.approx(125_000.0)


def test_shared_pose_cancels_per_bin():
    covariance = np.eye(6) / 64.0
    pose = PoseCovariance(covariance, np.zeros(3), {"a": 0, "b": 0, "c": 0})
    grid = GapGrid(np.array([0, 1, 0]), np.array([0, 0, 1]), 5.,
                   np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))
    weights = {"a": 1.0, "b": np.array([-1., 0., 0.]), "c": np.array([0., -1., -1.])}
    uncertainty = GapUncertainty(pose, 0.05, 100.)

    result = gap_summary(np.zeros(3), grid, uncertainty, a="a", b="a", n_points_b=3, coeffs=weights)

    assert result["sigma_um"] == 0.0
    assert result["tilt_sigma_urad"] == 0.0
    assert result["sigma_with_surface_um"] == pytest.approx(50 * np.sqrt(1 + 1 / 9 + 4 / 9))
    assert result["tilt_sigma_with_surface_urad"] > 0.0


@pytest.mark.parametrize("references", [("b", "c", "d"), ("d", "c", "b")])
def test_three_ties_share_one_pose(references):
    normal = np.array([0., 0., 1.])
    u, v = np.array([1., 0., 0.]), np.array([0., 1., 0.])
    indices = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    face = OverlapFaceSamples(
        scan="a", seed=np.zeros(3), origin=np.zeros(3), n=normal, u=u, v=v, bin_mm=5.,
        n_points=4, mad_um=0., beyond=False, bins_i=indices[0], bins_j=indices[1],
        h=np.zeros(4), uvh=np.empty((0, 3)), index=np.empty(0, dtype=int),
    )
    position_columns = dict.fromkeys(("a", *references), 0)
    pose = PoseCovariance(np.eye(6) / 64., np.zeros(3), position_columns)
    ordinary = np.column_stack(((face.bins_i + 0.5) * 5., (face.bins_j + 0.5) * 5., np.zeros(4)))
    seen = {}
    for scan in ("a", *references):
        points = np.repeat(ordinary, GAP_MIN_POINTS, axis=0)
        seen[scan] = (points, np.arange(len(points)), "band", None)

    _, compared = compare_scans(face, seen, pose=pose)
    result = compared["a"].summary
    scan_order = ("a", *references)
    heights = np.zeros((len(scan_order), len(ordinary)))
    difference, weights, counts = face_comparison._difference_from_consensus(
        0, [1, 2, 3], scan_order, heights, np.isfinite(heights))
    grid = GapGrid(*indices, 5., face.origin, normal, u, v)
    analytical = gap_summary(difference, grid, GapUncertainty(pose, 0.05, 100.), a="a", b="a",
                            n_points_b=len(seen["a"][0]), coeffs=weights, median_pose_weights=counts)

    assert analytical["sigma_um"] == 0.0
    assert result["tilt_sigma_urad"] == 0.0
    assert result["tilt_sigma_with_surface_urad"] > 0.0


@pytest.mark.parametrize("references", [("b", "c", "d", "fixed"), ("fixed", "d", "c", "b")])
def test_middle_ties_keep_distinct_poses(references):
    normal = np.array([0., 0., 1.])
    u, v = np.array([1., 0., 0.]), np.array([0., 1., 0.])
    indices = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    face = OverlapFaceSamples(
        scan="a", seed=np.zeros(3), origin=np.zeros(3), n=normal, u=u, v=v, bin_mm=5.,
        n_points=4, mad_um=0., beyond=False, bins_i=indices[0], bins_j=indices[1],
        h=np.zeros(4), uvh=np.empty((0, 3)), index=np.empty(0, dtype=int),
    )
    covariance = np.eye(12) / 64.
    covariance[:6, 6:] = covariance[6:, :6] = np.eye(6) / 128.
    pose = PoseCovariance(covariance, np.zeros(3), {"a": 0, "b": 0, "c": 6, "d": 6},
                          fixed_scans=frozenset({"fixed"}))
    heights = {"a": 0.01, "b": 0., "c": 0., "d": 0.02, "fixed": 0.02}
    seen = {}
    for scan in ("a", *references):
        centers = np.column_stack(((face.bins_i + 0.5) * 5., (face.bins_j + 0.5) * 5.,
                                   np.full(4, heights[scan])))
        points = np.repeat(centers, GAP_MIN_POINTS, axis=0)
        seen[scan] = (points, np.arange(len(points)), "band", None)

    _, compared = compare_scans(face, seen, pose=pose)
    result = compared["a"].summary

    assert result["tilt_sigma_urad"] == pytest.approx(np.sqrt((0.75**2 + 0.5**2 - 0.75 * 0.5) / 64.) * 1e6)


def test_sampled_height_skips_analysis(monkeypatch):
    pose = PoseCovariance(np.eye(6), np.zeros(3), {"a": 0})
    grid = GapGrid(np.array([0]), np.array([0]), 5.,
                   np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))
    uncertainty = GapUncertainty(pose, 0.05, 100.)
    monkeypatch.setattr(face_comparison, "scan_pose_covariance", lambda *_args, **_kw: pytest.fail("unused height"))

    result = gap_summary(np.zeros(1), grid, uncertainty, a="fixed", b="a", n_points_b=1, median_sigma_mm=0.01)

    assert result["sigma_um"] == 10.
    assert result["sigma_with_surface_um"] == pytest.approx(1000 * np.sqrt(0.01 ** 2 + 2 * 0.05 ** 2))


def test_pair_columns_skip_tilt(monkeypatch):
    grid = GapGrid(np.array([0, 1, 0]), np.array([0, 0, 1]), 5.,
                   np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))
    uncertainty = GapUncertainty(None, 0.05, 100.)
    monkeypatch.setattr(face_comparison, "fit_gap_tilt", lambda *_: pytest.fail("unused tilt"))

    pairs = face_comparison._pair_summaries(0, [1], np.zeros((2, 3)), ["a", "b"], grid, uncertainty, 3, None)

    assert pairs["b"]["n_bins"] == 3
    assert "tilt_urad" not in pairs["b"]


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
