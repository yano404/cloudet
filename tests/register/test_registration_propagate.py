"""Synthetic tests for plane uncertainty propagation (pose + fit)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.core.pose_uncertainty import (
    PlaneObservation,
    PoseCovariance,
    gap_pose_variance,
    plane_pair_gap,
    register_plane,
    scan_block,
)
from cloudet.core.plane_uncertainty import plane_fit_variance
from cloudet.core.se3 import apply, make_transform, so3_exp, twist_retract
from cloudet.register.overlap_analysis import check_overlap_points


def _spd(dim: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(dim, dim))
    return scale * (A @ A.T) + np.eye(dim) * (scale * 1e-3)


def _two_scan_pose(*, corr: float = 0.8, sigma_t: float = 0.1, seed: int = 0) -> PoseCovariance:
    """Two free scans with correlated translation along z; scan_0 fixed."""
    rng = np.random.default_rng(seed)
    # State: [xi_1 (6), xi_2 (6)]. Build a correlated SPD block.
    C = np.zeros((12, 12))
    # Rotation blocks small and independent.
    C[:3, :3] = _spd(3, 1e-8, rng)
    C[6:9, 6:9] = _spd(3, 1e-8, rng)
    # Translation: strong correlation on z between the two scans.
    Ct = np.eye(3) * (sigma_t**2)
    Ct[2, 2] = sigma_t**2
    C[3:6, 3:6] = Ct
    C[9:12, 9:12] = Ct
    C[3:6, 9:12] = corr * Ct
    C[9:12, 3:6] = corr * Ct
    # Symmetrise / project to SPD if needed.
    C = 0.5 * (C + C.T)
    origin = np.array([1000.0, -200.0, 500.0])
    T0 = np.eye(4)
    T1 = make_transform(t=[10.0, 0.0, 0.0])
    T2 = make_transform(t=[20.0, 0.0, 5.0])
    return PoseCovariance(
        covariance=C,
        origin=origin,
        scan_columns={"scan_1": 0, "scan_2": 6},
        transforms={"scan_0": T0, "scan_1": T1, "scan_2": T2},
    )


def test_plane_variance_delta_stays():
    """Plane fit variance delta does not shrink."""
    assert plane_fit_variance(1, face_sigma_mm=0.05, sigma_point_mm=0.0) == pytest.approx(0.05**2)
    assert plane_fit_variance(10_000, face_sigma_mm=0.05, sigma_point_mm=0.0) == pytest.approx(0.05**2)
    v_small = plane_fit_variance(10, face_sigma_mm=0.0, sigma_point_mm=0.1)
    v_large = plane_fit_variance(1000, face_sigma_mm=0.0, sigma_point_mm=0.1)
    assert v_large == pytest.approx(v_small / 100)
    assert plane_fit_variance(100, face_sigma_mm=0.05, sigma_point_mm=0.1) == pytest.approx(
        0.05**2 + 0.1**2 / 100
    )


def test_registered_plane_maps_its_geometry():
    pose = _two_scan_pose()
    normal = np.array([0.0, 0.0, 1.0])
    center = np.array([1.0, 2.0, 3.0])
    observation = PlaneObservation("scan_1", normal, center, n_points=100)
    registered = register_plane(observation, pose)
    transform = pose.transforms["scan_1"]
    assert np.allclose(registered.normal, transform[:3, :3] @ normal)
    assert np.allclose(registered.center, apply(transform, center))
    assert registered.d == pytest.approx(-float(registered.normal @ registered.center))


def test_same_scan_pose_contribution_cancels():
    pose = _two_scan_pose(corr=0.5, sigma_t=0.2)
    # Two parallel planes in the same free scan, laterally offset.
    n = np.array([0.0, 0.0, 1.0])
    a = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=0.0)
    b = PlaneObservation("scan_1", n, [100.0, 50.0, 2.0], fit_var_mm2=0.0)
    gap = plane_pair_gap(a, b, pose)
    assert gap.var_pose_mm2 == 0.0
    assert gap.sigma_pose_mm == 0.0
    # Gap itself is the z difference in the registered frame (T is pure translation).
    assert gap.gap_mm == pytest.approx(-2.0)
    # Only fit terms remain when fit variance is restored.
    a2 = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=0.01)
    b2 = PlaneObservation("scan_1", n, [100.0, 50.0, 2.0], fit_var_mm2=0.04)
    gap2 = plane_pair_gap(a2, b2, pose)
    assert gap2.var_pose_mm2 == pytest.approx(0.0, abs=1e-18)
    assert gap2.var_fit_mm2 == pytest.approx(0.05)
    assert gap2.var_mm2 == pytest.approx(0.05)


def test_correlation_reduces_gap_variance():
    normal = [0.0, 0.0, 1.0]
    first_plane = PlaneObservation("scan_1", normal, [0.0, 0.0, 0.0], fit_var_mm2=0.0)
    second_plane = PlaneObservation("scan_2", normal, [0.0, 0.0, 0.0], fit_var_mm2=0.0)
    correlated = _two_scan_pose(corr=0.9, sigma_t=0.15)
    uncorrelated = _two_scan_pose(corr=0.0, sigma_t=0.15)

    correlated_gap = plane_pair_gap(first_plane, second_plane, correlated)
    uncorrelated_gap = plane_pair_gap(first_plane, second_plane, uncorrelated)

    assert uncorrelated_gap.var_pose_mm2 - correlated_gap.var_pose_mm2 == pytest.approx(2 * 0.9 * 0.15**2)


@pytest.mark.parametrize("cross,variance_b", [
    (1 + 2.0 ** -26, (1 + 2.0 ** -26) ** 2),
    (1 - 2.0 ** -53, 1.0),
])
def test_gap_keeps_small_pose_variance(cross, variance_b):
    covariance = np.zeros((12, 12))
    covariance[np.ix_([5, 11], [5, 11])] = [[1.0, cross], [cross, variance_b]]
    pose = PoseCovariance(covariance, np.zeros(3), {"a": 0, "b": 6}, {"a": np.eye(4), "b": np.eye(4)})
    top = PlaneObservation("a", [0, 0, 1], [0, 0, 16], fit_var_mm2=0)
    bottom = PlaneObservation("b", [0, 0, 1], [0, 0, 4], fit_var_mm2=0)
    axis = np.arange(0.5, 40., 1.)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))

    for first, second in ((top, bottom), (bottom, top)):
        gap = plane_pair_gap(first, second, pose)
        assert gap.var_pose_mm2 == 2.0 ** -52
        assert gap.sigma_mm == 2.0 ** -26
        overlap = check_overlap_points(first.scan, second.scan, points, points, pose)
        assert len(overlap.cells) == 1
        assert overlap.cells[0].sigma_um == 2.0 ** -26 * 1000


@pytest.mark.parametrize("cross,variance_b", [
    (1 + 2.0 ** -26, (1 + 2.0 ** -26) ** 2),
    (1 - 2.0 ** -53, 1.0),
])
def test_overlap_tilt_keeps_pose_variance(cross, variance_b):
    covariance = np.zeros((12, 12))
    covariance[np.ix_([0, 6], [0, 6])] = [[1., cross], [cross, variance_b]]
    pose = PoseCovariance(covariance, np.zeros(3), {"a": 0, "b": 6})
    axis = np.arange(0.5, 200., 1.)
    xx, yy = np.meshgrid(axis, axis)
    first = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    second = first + [0., 0., 0.01]

    for a, b, points_a, points_b in (("a", "b", first, second), ("b", "a", second, first)):
        result = check_overlap_points(a, b, points_a, points_b, pose)
        assert result.summary["tilt_cells"] == 4
        assert result.summary["tilt_sigma_urad"] == pytest.approx(2.0 ** -26 * 1e6, rel=1e-12)
        expected_surface = np.sqrt(2.0 ** -52 + 2 * 0.05 ** 2 / (4 * 50 ** 2)) * 1e6
        assert result.summary["tilt_sigma_delta_urad"] == pytest.approx(expected_surface, rel=1e-12)


def test_overlap_tilt_excludes_translation():
    covariance = np.zeros((12, 12))
    covariance[5, 5] = covariance[11, 11] = 1.0 / 64.0
    pose = PoseCovariance(covariance, np.zeros(3), {"a": 0, "b": 6})
    axis = np.arange(0.5, 200., 1.)
    xx, yy = np.meshgrid(axis, axis)
    first = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    second = first + [0., 0., 0.01]

    result = check_overlap_points("a", "b", first, second, pose)

    assert result.summary["tilt_cells"] == 4
    assert result.summary["tilt_sigma_urad"] == 0.0
    assert result.summary["mean_sigma_um"] > 0.0


def test_gap_variance_matches_sampling():
    """Gap pose variance matches monte carlo."""
    pose = _two_scan_pose(corr=0.6, sigma_t=0.12, seed=1)
    n = np.array([0.0, 0.0, 1.0])
    ca_exp = np.array([30.0, -10.0, 1.0])
    cb_exp = np.array([-20.0, 40.0, -1.5])
    a = PlaneObservation("scan_1", n, ca_exp, fit_var_mm2=0.0)
    b = PlaneObservation("scan_2", n, cb_exp, fit_var_mm2=0.0)
    ra, rb = register_plane(a, pose), register_plane(b, pose)
    var_lin = gap_pose_variance(
        ra.center, rb.center, rb.normal, pose, "scan_1", "scan_2"
    )

    rng = np.random.default_rng(2)
    # Draw joint twists for scan_1 and scan_2.
    C = pose.covariance
    # Symmetrise for numerical draws.
    C = 0.5 * (C + C.T)
    # Small eigenvalue floor.
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-18, None)
    L = V @ np.diag(np.sqrt(w))
    n_mc = 4000
    gaps = np.empty(n_mc)
    T1_0 = pose.transforms["scan_1"]
    T2_0 = pose.transforms["scan_2"]
    o = pose.origin
    for i in range(n_mc):
        xi = L @ rng.normal(size=12)
        dT1 = twist_retract(xi[:6], origin=o)
        dT2 = twist_retract(xi[6:], origin=o)
        T1 = dT1 @ T1_0
        T2 = dT2 @ T2_0
        ca = apply(T1, ca_exp)
        cb = apply(T2, cb_exp)
        nb = T2[:3, :3] @ n
        nb /= np.linalg.norm(nb)
        gaps[i] = float(nb @ (ca - cb))
    var_mc = float(np.var(gaps, ddof=1))
    assert var_lin == pytest.approx(var_mc, rel=0.08)


def test_plane_pair_gap_monte_carlo_with_fit():
    pose = _two_scan_pose(corr=0.4, sigma_t=0.08, seed=3)
    n = np.array([0.0, 0.0, 1.0])
    fit_a, fit_b = 0.02**2, 0.03**2
    a = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=fit_a)
    b = PlaneObservation("scan_2", n, [0.0, 0.0, 0.0], fit_var_mm2=fit_b)
    pred = plane_pair_gap(a, b, pose)

    rng = np.random.default_rng(4)
    C = 0.5 * (pose.covariance + pose.covariance.T)
    w, V = np.linalg.eigh(C)
    L = V @ np.diag(np.sqrt(np.clip(w, 1e-18, None)))
    n_mc = 5000
    gaps = np.empty(n_mc)
    T1_0 = pose.transforms["scan_1"]
    T2_0 = pose.transforms["scan_2"]
    o = pose.origin
    for i in range(n_mc):
        xi = L @ rng.normal(size=12)
        ea = rng.normal(scale=np.sqrt(fit_a))
        eb = rng.normal(scale=np.sqrt(fit_b))
        T1 = twist_retract(xi[:6], origin=o) @ T1_0
        T2 = twist_retract(xi[6:], origin=o) @ T2_0
        # Fit error: shift the exported center along the scan-frame normal.
        ca = apply(T1, np.array([0.0, 0.0, 0.0]) + ea * n)
        cb = apply(T2, np.array([0.0, 0.0, 0.0]) + eb * n)
        nb = T2[:3, :3] @ n
        nb /= np.linalg.norm(nb)
        gaps[i] = float(nb @ (ca - cb))
    sigma_mc = float(np.std(gaps, ddof=1))
    assert pred.sigma_mm == pytest.approx(sigma_mc, rel=0.08)


def test_scan_block_reads_cross_covariance():
    pose = _two_scan_pose(corr=0.7)
    assert np.array_equal(scan_block(pose, "scan_1", "scan_2"), pose.covariance[:6, 6:])
    assert np.array_equal(scan_block(pose, "scan_1", "scan_1"), pose.covariance[:6, :6])


def test_fixed_scan_has_no_cross_covariance():
    pose = _two_scan_pose(corr=0.7)
    assert np.allclose(scan_block(pose, "scan_0", "scan_1"), 0)
