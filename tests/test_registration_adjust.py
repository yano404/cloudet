"""Joint adjustment on synthetic leapfrog chains with known per-scan errors."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.registration import MarkerSet, Observation, Scan, ScanSet
from cloudet.registration.adjust import PairEdge, adjust, point_to_plane_information
from cloudet.registration.se3 import (
    apply,
    make_transform,
    shift_information,
    so3_exp,
    so3_log,
    translate,
    twist_retract,
)

# Survey-like magnitudes: thousands of mm from the origin.
BASE = np.array([2500.0, -800.0, 3200.0])
STEP = np.array([700.0, 150.0, 0.0])


def _chain(n_scans=5, markers_per_link=4, seed=0):
    """Scan k is centred at BASE + k*STEP; true corrections grow along the chain."""
    rng = np.random.default_rng(seed)
    ids = [f"scan_{k + 1}" for k in range(n_scans)]
    centers = {s: BASE + k * STEP for k, s in enumerate(ids)}
    truth = {ids[0]: np.eye(4)}
    for k, s in enumerate(ids[1:], start=1):
        omega = rng.normal(scale=3e-4, size=3) * k
        t = rng.normal(scale=0.3, size=3) * k
        truth[s] = make_transform(so3_exp(omega), t)
    world = {}
    for k in range(n_scans - 1):
        mid = 0.5 * (centers[ids[k]] + centers[ids[k + 1]])
        for j in range(markers_per_link):
            world[f"M{k}_{j}"] = (ids[k], ids[k + 1], mid + rng.uniform(-200, 200, size=3))
    return ids, centers, truth, world


def _scanset(ids, disabled=()):
    return ScanSet(
        [Scan(s, f"ply/{s}.ply", fixed=(i == 0), enabled=s not in disabled) for i, s in enumerate(ids)]
    )


def _markers(truth, world, sigma=0.03, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    obs = []
    for m, (a, b, X) in world.items():
        for s in (a, b):
            x = apply(np.linalg.inv(truth[s]), X) + rng.normal(scale=noise, size=3) * (noise > 0)
            obs.append(Observation(s, m, tuple(x)))
    return MarkerSet(obs, sigma_mm=sigma)


def _box_information(center, sigma=0.02, n_per_plane=200, seed=2, weights=(1.0, 1.0, 1.0)):
    """Points on three orthogonal planes around ``center``; info about (0,0,0)."""
    rng = np.random.default_rng(seed)
    pts, nrm = [], []
    for axis, w in zip(range(3), weights):
        k = max(int(n_per_plane * w), 0)
        if k == 0:
            continue
        p = center + rng.uniform(-150, 150, size=(k, 3))
        p[:, axis] = center[axis]
        n = np.zeros((k, 3))
        n[:, axis] = 1.0
        pts.append(p)
        nrm.append(n)
    return point_to_plane_information(np.vstack(pts), np.vstack(nrm), sigma)


def _edges(ids, centers, truth, noise=False, seed=3, weights=(1.0, 1.0, 1.0)):
    rng = np.random.default_rng(seed)
    out = []
    for a, b in zip(ids, ids[1:]):
        mid = 0.5 * (centers[a] + centers[b])
        H = _box_information(mid, weights=weights)
        Tij = np.linalg.inv(truth[b]) @ truth[a]
        if noise:
            delta = rng.multivariate_normal(np.zeros(6), np.linalg.inv(H))
            Tij = np.linalg.inv(truth[b]) @ np.linalg.inv(twist_retract(delta)) @ truth[a]
        out.append(PairEdge(a, b, Tij, H))
    return out


def _max_point_error(result, truth, centers):
    err = 0.0
    for s, T in result.transforms.items():
        c = centers[s]
        err = max(err, float(np.linalg.norm(apply(T, c) - apply(truth[s], c))))
    return err


# --- se3 helpers -------------------------------------------------------------


def test_so3_exp_log_roundtrip():
    w = np.array([1e-3, -2e-4, 5e-4])
    assert np.allclose(so3_log(so3_exp(w)), w, atol=1e-15)
    R = so3_exp([0.0, 0.0, 1.2])
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.allclose(so3_log(R), [0.0, 0.0, 1.2])


def test_shift_information_preserves_quadratic_form():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-100, 100, size=(50, 3)) + BASE
    nrm = rng.normal(size=(50, 3))
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    a, b = np.zeros(3), BASE + 37.0
    Ha = point_to_plane_information(pts, nrm, 0.02, origin=a)
    Hb = point_to_plane_information(pts, nrm, 0.02, origin=b)
    assert np.allclose(shift_information(Ha, a, b), Hb, rtol=1e-9, atol=1e-6)


def test_point_to_plane_information_constrains_only_normal():
    pts = np.array([[x, y, 0.0] for x in range(-5, 6) for y in range(-5, 6)], dtype=float)
    nrm = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
    H = point_to_plane_information(pts, nrm, 0.02)
    w = np.linalg.eigvalsh(H)
    assert np.sum(w > 1e-9 * w.max()) == 3  # tz, rx, ry


# --- recovery ----------------------------------------------------------------


@pytest.mark.parametrize("use_markers,use_edges", [(True, True), (True, False), (False, True)])
def test_recovers_known_corrections(use_markers, use_edges):
    ids, centers, truth, world = _chain()
    res = adjust(
        _scanset(ids),
        _markers(truth, world) if use_markers else None,
        _edges(ids, centers, truth) if use_edges else (),
        centers=centers,
    )
    assert res.converged
    assert _max_point_error(res, truth, centers) < 1e-6
    assert np.array_equal(res.transforms["scan_1"], np.eye(4))
    if use_markers:
        for m, (_, _, X) in world.items():
            assert np.allclose(res.markers[m], X, atol=1e-6)


def test_result_does_not_depend_on_origin_or_global_offset():
    ids, centers, truth, world = _chain(seed=5)
    markers = _markers(truth, world, noise=0.03)
    edges = _edges(ids, centers, truth, noise=True)
    ref = adjust(_scanset(ids), markers, edges, centers=centers)

    other = adjust(_scanset(ids), markers, edges, centers=centers, origin=(0.0, 0.0, 0.0))
    for s in ids:
        assert np.allclose(other.transforms[s], ref.transforms[s], atol=1e-9)

    off = np.array([3000.0, -3000.0, 3000.0])
    sh_markers = MarkerSet(
        [Observation(o.scan, o.marker, tuple(np.add(o.xyz, off))) for o in markers],
        sigma_mm=markers.sigma_mm,
    )
    sh_edges = [
        PairEdge(e.source, e.target, translate(off) @ e.transform @ translate(-off),
                 e.information, information_origin=tuple(off))
        for e in edges
    ]
    shifted = adjust(
        _scanset(ids), sh_markers, sh_edges, centers={s: c + off for s, c in centers.items()}
    )
    for s in ids:
        back = translate(-off) @ shifted.transforms[s] @ translate(off)
        assert np.allclose(back, ref.transforms[s], atol=1e-9)
    assert shifted.classes["markers"].chi2 == pytest.approx(ref.classes["markers"].chi2, rel=1e-6)


# --- statistics ----------------------------------------------------------------


def test_variance_factors_near_one_with_correct_noise():
    ids, centers, truth, world = _chain(n_scans=8, markers_per_link=8, seed=11)
    res = adjust(
        _scanset(ids),
        _markers(truth, world, sigma=0.03, noise=0.03, seed=12),
        _edges(ids, centers, truth, noise=True, seed=13),
        centers=centers,
    )
    assert 0.5 < res.classes["markers"].variance_factor < 2.0
    assert 0.2 < res.classes["edges"].variance_factor < 4.0
    assert res.classes["markers"].dof == 3 * 2 * 7 * 8
    assert res.classes["edges"].dof == 6 * 7


def test_variance_components_reweights_underestimated_markers():
    ids, centers, truth, world = _chain(n_scans=8, markers_per_link=8, seed=11)
    markers = _markers(truth, world, sigma=0.01, noise=0.03, seed=12)
    edges = _edges(ids, centers, truth, noise=True, seed=13)
    plain = adjust(_scanset(ids), markers, edges, centers=centers)
    assert plain.classes["markers"].variance_factor > 4.0

    vce = adjust(_scanset(ids), markers, edges, centers=centers, variance_components=True)
    st = vce.classes["markers"]
    assert st.variance_factor > 4.0
    assert st.weight_scale * st.variance_factor == pytest.approx(1.0, rel=1e-2)
    assert _max_point_error(vce, truth, centers) < 0.2


# --- diagnostics ----------------------------------------------------------------


def test_hops_follow_the_chain_and_disabled_scans_are_ignored():
    ids, centers, truth, world = _chain(n_scans=5)
    res = adjust(_scanset(ids, disabled={"scan_5"}), _markers(truth, world),
                 _edges(ids, centers, truth), centers=centers)
    assert {s: d.hops for s, d in res.scans.items()} == {
        "scan_1": 0, "scan_2": 1, "scan_3": 2, "scan_4": 3,
    }
    assert "scan_5" not in res.transforms


def test_weak_direction_points_along_poorly_constrained_axis():
    ids, centers, truth, _ = _chain(n_scans=2)
    edges = _edges(ids, centers, truth, weights=(1.0, 0.02, 1.0))  # few y-normal points
    res = adjust(_scanset(ids), None, edges, centers=centers)
    d = res.scans["scan_2"]
    assert abs(d.translation_weak_direction[1]) > 0.99
    assert d.translation_std_max_mm > 0.0
    assert res.scans["scan_1"].translation_std_max_mm == 0.0


def test_point_covariance_matches_monte_carlo():
    ids, centers, truth, _ = _chain(n_scans=5, seed=21)
    far = centers["scan_5"] + np.array([400.0, 300.0, -200.0])
    errs, pred = [], None
    for k in range(150):
        res = adjust(_scanset(ids), None, _edges(ids, centers, truth, noise=True, seed=100 + k),
                     centers=centers)
        errs.append(apply(res.transforms["scan_5"], far) - apply(truth["scan_5"], far))
        if pred is None:
            pred = res.point_covariance("scan_5", far)
            assert np.allclose(res.point_covariance("scan_1", far), 0.0)
            assert res.scan_covariance("scan_5").shape == (6, 6)
    emp = np.cov(np.array(errs).T)
    assert np.trace(emp) == pytest.approx(np.trace(pred), rel=0.3)


def test_point_covariance_does_not_depend_on_origin():
    ids, centers, truth, world = _chain(seed=5)
    markers = _markers(truth, world, noise=0.03)
    edges = _edges(ids, centers, truth, noise=True)
    x = centers["scan_4"] + 123.0
    a = adjust(_scanset(ids), markers, edges, centers=centers)
    b = adjust(_scanset(ids), markers, edges, centers=centers, origin=(0.0, 0.0, 0.0))
    assert np.allclose(a.point_covariance("scan_4", x), b.point_covariance("scan_4", x), rtol=1e-6)


def test_displacement_is_reported_at_scan_center():
    ids, centers, truth, world = _chain()
    res = adjust(_scanset(ids), _markers(truth, world), centers=centers)
    for s in ids:
        expect = apply(truth[s], centers[s]) - centers[s]
        assert np.allclose(res.scans[s].displacement, expect, atol=1e-6)


# --- errors ----------------------------------------------------------------------


def test_requires_a_fixed_scan():
    ids, centers, truth, world = _chain(n_scans=2)
    scans = ScanSet([Scan(s, f"{s}.ply") for s in ids])
    with pytest.raises(ValueError, match="fixed"):
        adjust(scans, _markers(truth, world))


def test_unlinked_scan_is_reported():
    ids, centers, truth, world = _chain(n_scans=3)
    world = {m: v for m, v in world.items() if v[1] != "scan_3"}
    with pytest.raises(ValueError, match="scan_3"):
        adjust(_scanset(ids), _markers(truth, world))


def test_collinear_markers_leave_rotation_undetermined():
    ids, centers, truth, _ = _chain(n_scans=2)
    world = {
        f"L{j}": ("scan_1", "scan_2", BASE + np.array([100.0 * j, 0.0, 0.0])) for j in range(4)
    }
    with pytest.raises(ValueError, match="undetermined"):
        adjust(_scanset(ids), _markers(truth, world))


def test_missing_sigma_needs_default():
    ids, centers, truth, world = _chain(n_scans=2)
    markers = _markers(truth, world)
    markers.sigma_mm = None
    with pytest.raises(ValueError, match="sigma"):
        adjust(_scanset(ids), markers)
    assert adjust(_scanset(ids), markers, default_sigma_mm=0.03).converged
