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


@pytest.mark.parametrize("include_cross", [True, False])
def test_same_scan_pose_contribution_cancels(include_cross):
    pose = _two_scan_pose(corr=0.5, sigma_t=0.2)
    # Two parallel planes in the same free scan, laterally offset.
    n = np.array([0.0, 0.0, 1.0])
    a = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=0.0)
    b = PlaneObservation("scan_1", n, [100.0, 50.0, 2.0], fit_var_mm2=0.0)
    gap = plane_pair_gap(a, b, pose, include_cross=include_cross)
    assert gap.var_pose_mm2 == pytest.approx(0.0, abs=1e-18)
    assert gap.sigma_pose_mm == pytest.approx(0.0, abs=1e-9)
    # Gap itself is the z difference in the registered frame (T is pure translation).
    assert gap.gap_mm == pytest.approx(-2.0)
    # Only fit terms remain when fit variance is restored.
    a2 = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=0.01)
    b2 = PlaneObservation("scan_1", n, [100.0, 50.0, 2.0], fit_var_mm2=0.04)
    gap2 = plane_pair_gap(a2, b2, pose, include_cross=include_cross)
    assert gap2.var_pose_mm2 == pytest.approx(0.0, abs=1e-18)
    assert gap2.var_fit_mm2 == pytest.approx(0.05)
    assert gap2.var_mm2 == pytest.approx(0.05)


def test_cross_terms_change_uncertainty():
    """Dropping cross terms changes uncertainty."""
    pose = _two_scan_pose(corr=0.9, sigma_t=0.15)
    n = np.array([0.0, 0.0, 1.0])
    # Same physical plane seen in two scans (centers differ only by the known T).
    # In exported frames: z=0 plane in both; after T they sit at different z.
    a = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=1e-8)
    b = PlaneObservation("scan_2", n, [0.0, 0.0, 0.0], fit_var_mm2=1e-8)
    with_cross = plane_pair_gap(a, b, pose, include_cross=True)
    no_cross = plane_pair_gap(a, b, pose, include_cross=False)
    assert with_cross.var_pose_mm2 != pytest.approx(no_cross.var_pose_mm2, rel=1e-6, abs=1e-12)
    # High positive translation correlation along n reduces relative pose variance.
    assert with_cross.var_pose_mm2 < no_cross.var_pose_mm2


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


def test_scan_block_respects_include_cross():
    pose = _two_scan_pose(corr=0.7)
    Q = scan_block(pose, "scan_1", "scan_2", include_cross=True)
    assert np.linalg.norm(Q) > 0
    assert np.allclose(scan_block(pose, "scan_1", "scan_2", include_cross=False), 0)
    assert np.allclose(
        scan_block(pose, "scan_1", "scan_1"),
        pose.covariance[0:6, 0:6],
    )
    assert np.allclose(scan_block(pose, "scan_0", "scan_1"), 0)
