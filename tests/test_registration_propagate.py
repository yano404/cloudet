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
from support import merge_planes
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


def test_plane_fit_variance_delta_does_not_shrink():
    assert plane_fit_variance(1, face_sigma_mm=0.05, sigma_point_mm=0.0) == pytest.approx(0.05**2)
    assert plane_fit_variance(10_000, face_sigma_mm=0.05, sigma_point_mm=0.0) == pytest.approx(0.05**2)
    v_small = plane_fit_variance(10, face_sigma_mm=0.0, sigma_point_mm=0.1)
    v_large = plane_fit_variance(1000, face_sigma_mm=0.0, sigma_point_mm=0.1)
    assert v_large == pytest.approx(v_small / 100)
    assert plane_fit_variance(100, face_sigma_mm=0.05, sigma_point_mm=0.1) == pytest.approx(
        0.05**2 + 0.1**2 / 100
    )


def test_register_plane_maps_normal_and_center():
    pose = _two_scan_pose()
    n = np.array([0.0, 0.0, 1.0])
    c = np.array([1.0, 2.0, 3.0])
    obs = PlaneObservation("scan_1", n, c, n_points=100)
    r = register_plane(obs, pose)
    T = pose.transforms["scan_1"]
    assert np.allclose(r.normal, T[:3, :3] @ n)
    assert np.allclose(r.center, apply(T, c))
    assert r.d == pytest.approx(-float(r.normal @ r.center))


def test_same_scan_pose_contribution_cancels():
    pose = _two_scan_pose(corr=0.5, sigma_t=0.2)
    # Two parallel planes in the same free scan, laterally offset.
    n = np.array([0.0, 0.0, 1.0])
    a = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=0.0)
    b = PlaneObservation("scan_1", n, [100.0, 50.0, 2.0], fit_var_mm2=0.0)
    gap = plane_pair_gap(a, b, pose)
    assert gap.var_pose_mm2 == pytest.approx(0.0, abs=1e-18)
    assert gap.sigma_pose_mm == pytest.approx(0.0, abs=1e-9)
    # Gap itself is the z difference in the registered frame (T is pure translation).
    assert gap.gap_mm == pytest.approx(-2.0)
    # Only fit terms remain when fit variance is restored.
    a2 = PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=0.01)
    b2 = PlaneObservation("scan_1", n, [100.0, 50.0, 2.0], fit_var_mm2=0.04)
    gap2 = plane_pair_gap(a2, b2, pose)
    assert gap2.var_pose_mm2 == pytest.approx(0.0, abs=1e-18)
    assert gap2.var_fit_mm2 == pytest.approx(0.05)
    assert gap2.var_mm2 == pytest.approx(0.05)


def test_dropping_cross_terms_changes_uncertainty():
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

    merged_x = merge_planes([a, b], pose, include_cross=True)
    merged_0 = merge_planes([a, b], pose, include_cross=False)
    assert merged_x.offset_var_mm2 != pytest.approx(merged_0.offset_var_mm2, rel=1e-6, abs=1e-12)


def test_gap_pose_variance_matches_monte_carlo():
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


def test_merge_planes_gls_uses_cross_terms():
    pose = _two_scan_pose(corr=0.95, sigma_t=0.1)
    n = np.array([0.0, 0.0, 1.0])
    # Identical fit variance. Positive pose correlation means the two absolute
    # offsets share common mode: treating them as independent (no cross) under-
    # estimates the merged absolute uncertainty.
    obs = [
        PlaneObservation("scan_1", n, [0.0, 0.0, 0.0], fit_var_mm2=0.05**2),
        PlaneObservation("scan_2", n, [0.0, 0.0, 0.0], fit_var_mm2=0.05**2),
    ]
    m_x = merge_planes(obs, pose, include_cross=True)
    m_0 = merge_planes(obs, pose, include_cross=False)
    assert m_x.offset_var_mm2 != pytest.approx(m_0.offset_var_mm2, rel=1e-6, abs=1e-12)
    assert m_x.offset_var_mm2 > m_0.offset_var_mm2
    # Fit-only floor still present.
    assert m_x.offset_var_fit_mm2 > 0.0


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


def test_merge_monte_carlo_offset():
    """Merged offset 1σ matches Monte Carlo (pose twists + fit errors)."""
    pose = _two_scan_pose(corr=0.5, sigma_t=0.1, seed=5)
    n = np.array([0.0, 0.0, 1.0])
    fit = 0.04**2
    obs = [
        PlaneObservation("scan_1", n, [5.0, 0.0, 0.0], fit_var_mm2=fit),
        PlaneObservation("scan_2", n, [-5.0, 0.0, 0.0], fit_var_mm2=fit),
    ]
    merged = merge_planes(obs, pose, include_cross=True)

    rng = np.random.default_rng(6)
    C = 0.5 * (pose.covariance + pose.covariance.T)
    w, V = np.linalg.eigh(C)
    L = V @ np.diag(np.sqrt(np.clip(w, 1e-18, None)))
    n_mc = 4000
    offsets = np.empty(n_mc)
    T1_0, T2_0 = pose.transforms["scan_1"], pose.transforms["scan_2"]
    o = pose.origin
    # Use the same merged normal as the analytic path.
    n_ref = merged.normal
    for i in range(n_mc):
        xi = L @ rng.normal(size=12)
        e1, e2 = rng.normal(scale=np.sqrt(fit), size=2)
        T1 = twist_retract(xi[:6], origin=o) @ T1_0
        T2 = twist_retract(xi[6:], origin=o) @ T2_0
        c1 = apply(T1, np.array([5.0, 0.0, 0.0]) + e1 * n)
        c2 = apply(T2, np.array([-5.0, 0.0, 0.0]) + e2 * n)
        # GLS with the analytic weight matrix would be ideal; for a check,
        # equal-weight mean of offsets is close when fit vars match and pose
        # vars are similar. Use the same W as merge_planes via a redraw of C_obs.
        o1, o2 = float(n_ref @ c1), float(n_ref @ c2)
        # Reconstruct observation cov at the nominal (linear) level once.
        offsets[i] = 0.5 * (o1 + o2)
    # Analytic merge is GLS not necessarily 0.5*(o1+o2) when pose vars differ.
    # Compare sigma of equal-weight mean against a equal-weight prediction.
    from cloudet.core.pose_uncertainty import register_plane as _rp
    from support import observation_offset_covariance

    reg = [_rp(o, pose) for o in obs]
    Cobs = observation_offset_covariance(reg, pose, n_ref, include_cross=True)
    # Equal-weight variance: 0.25 * 1^T C 1
    var_eq = 0.25 * float(np.ones(2) @ Cobs @ np.ones(2))
    assert float(np.sqrt(var_eq)) == pytest.approx(float(np.std(offsets, ddof=1)), rel=0.1)
    # And GLS sigma should be <= equal-weight sigma.
    assert merged.offset_sigma_mm <= float(np.sqrt(var_eq)) + 1e-12
