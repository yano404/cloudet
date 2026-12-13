"""Joint adjustment on synthetic leapfrog chains with known per-scan errors."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.data.markers import MarkerSet, Observation
from cloudet.data.scans import Scan, ScanSet
from cloudet.register.adjust import AdjustOptions, PairEdge, adjust, point_to_plane_information
from cloudet.core.se3 import apply, make_transform, shift_information, so3_exp, so3_log, translate, twist_retract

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


def test_shift_preserves_quadratic_form():
    """Shift information preserves quadratic form."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(-100, 100, size=(50, 3)) + BASE
    nrm = rng.normal(size=(50, 3))
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    a, b = np.zeros(3), BASE + 37.0
    Ha = point_to_plane_information(pts, nrm, 0.02, origin=a)
    Hb = point_to_plane_information(pts, nrm, 0.02, origin=b)
    assert np.allclose(shift_information(Ha, a, b), Hb, rtol=1e-9, atol=1e-6)


def test_point_to_plane_holds_only_normal():
    """Point to plane information constrains only normal."""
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
        options=AdjustOptions(centers=centers),
    )
    assert res.converged
    assert _max_point_error(res, truth, centers) < 1e-6
    assert np.array_equal(res.transforms["scan_1"], np.eye(4))
    if use_markers:
        for m, (_, _, X) in world.items():
            assert np.allclose(res.markers[m], X, atol=1e-6)


def test_pose_is_invariant_to_origin():
    """Result does not depend on origin or global offset."""
    ids, centers, truth, world = _chain(seed=5)
    markers = _markers(truth, world, noise=0.03)
    edges = _edges(ids, centers, truth, noise=True)
    ref = adjust(_scanset(ids), markers, edges, options=AdjustOptions(centers=centers))

    other = adjust(_scanset(ids), markers, edges, options=AdjustOptions(centers=centers, origin=(0.0, 0.0, 0.0)))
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
        _scanset(ids), sh_markers, sh_edges, options=AdjustOptions(centers={s: c + off for s, c in centers.items()})
    )
    for s in ids:
        back = translate(-off) @ shifted.transforms[s] @ translate(off)
        assert np.allclose(back, ref.transforms[s], atol=1e-9)
    assert shifted.classes["markers"].chi2 == pytest.approx(ref.classes["markers"].chi2, rel=1e-6)


# --- statistics ----------------------------------------------------------------


def test_correct_noise_gives_unit_factors():
    """Variance factors near one with correct noise."""
    ids, centers, truth, world = _chain(n_scans=8, markers_per_link=8, seed=11)
    res = adjust(
        _scanset(ids),
        _markers(truth, world, sigma=0.03, noise=0.03, seed=12),
        _edges(ids, centers, truth, noise=True, seed=13),
        options=AdjustOptions(centers=centers),
    )
    assert 0.5 < res.classes["markers"].variance_factor < 2.0
    assert 0.2 < res.classes["edges"].variance_factor < 4.0
    assert res.classes["markers"].dof == 3 * 2 * 7 * 8
    assert res.classes["edges"].dof == 6 * 7


def test_vce_reweights_optimistic_markers():
    """Variance components reweights underestimated markers."""
    ids, centers, truth, world = _chain(n_scans=8, markers_per_link=8, seed=11)
    markers = _markers(truth, world, sigma=0.01, noise=0.03, seed=12)
    edges = _edges(ids, centers, truth, noise=True, seed=13)
    plain = adjust(_scanset(ids), markers, edges, options=AdjustOptions(centers=centers))
    assert plain.classes["markers"].variance_factor > 4.0

    vce = adjust(_scanset(ids), markers, edges, options=AdjustOptions(centers=centers, variance_components=True))
    st = vce.classes["markers"]
    assert st.variance_factor > 4.0
    assert st.weight_scale * st.variance_factor == pytest.approx(1.0, rel=1e-2)
    assert _max_point_error(vce, truth, centers) < 0.2


# --- diagnostics ----------------------------------------------------------------


@pytest.fixture(scope="module")
def partly_disabled_chain():
    ids, centers, truth, world = _chain(n_scans=5)
    res = adjust(_scanset(ids, disabled={"scan_5"}), _markers(truth, world),
                 _edges(ids, centers, truth), options=AdjustOptions(centers=centers))
    return res


def test_hops_follow_the_enabled_chain(partly_disabled_chain):
    assert {scan: detail.hops for scan, detail in partly_disabled_chain.scans.items()} == {
        "scan_1": 0, "scan_2": 1, "scan_3": 2, "scan_4": 3,
    }


def test_a_disabled_scan_has_no_transform(partly_disabled_chain):
    assert "scan_5" not in partly_disabled_chain.transforms


def test_weak_direction_follows_loose_axis():
    """Weak direction points along poorly constrained axis."""
    ids, centers, truth, _ = _chain(n_scans=2)
    edges = _edges(ids, centers, truth, weights=(1.0, 0.02, 1.0))  # few y-normal points
    res = adjust(_scanset(ids), None, edges, options=AdjustOptions(centers=centers))
    d = res.scans["scan_2"]
    assert abs(d.translation_weak_direction[1]) > 0.99
    assert d.translation_std_max_mm > 0.0
    assert res.scans["scan_1"].translation_std_max_mm == 0.0


def test_point_covariance_matches_sampling():
    """Point covariance matches monte carlo."""
    ids, centers, truth, _ = _chain(n_scans=5, seed=21)
    far = centers["scan_5"] + np.array([400.0, 300.0, -200.0])
    errs, pred = [], None
    for k in range(150):
        res = adjust(_scanset(ids), None, _edges(ids, centers, truth, noise=True, seed=100 + k),
                     options=AdjustOptions(centers=centers))
        errs.append(apply(res.transforms["scan_5"], far) - apply(truth["scan_5"], far))
        if pred is None:
            pred = res.point_covariance("scan_5", far)
            assert np.allclose(res.point_covariance("scan_1", far), 0.0)
            assert res.scan_covariance("scan_5").shape == (6, 6)
    emp = np.cov(np.array(errs).T)
    assert np.trace(emp) == pytest.approx(np.trace(pred), rel=0.3)


def test_point_covariance_ignores_origin():
    """Point covariance does not depend on origin."""
    ids, centers, truth, world = _chain(seed=5)
    markers = _markers(truth, world, noise=0.03)
    edges = _edges(ids, centers, truth, noise=True)
    x = centers["scan_4"] + 123.0
    a = adjust(_scanset(ids), markers, edges, options=AdjustOptions(centers=centers))
    b = adjust(_scanset(ids), markers, edges, options=AdjustOptions(centers=centers, origin=(0.0, 0.0, 0.0)))
    assert np.allclose(a.point_covariance("scan_4", x), b.point_covariance("scan_4", x), rtol=1e-6)


def test_displacement_uses_scan_centre():
    """Displacement is reported at scan center."""
    ids, centers, truth, world = _chain()
    res = adjust(_scanset(ids), _markers(truth, world), options=AdjustOptions(centers=centers))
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


def test_collinear_markers_leave_rotation():
    """Collinear markers leave rotation undetermined."""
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
    assert adjust(_scanset(ids), markers, options=AdjustOptions(default_sigma_mm=0.03)).converged


# --- stickers: separate sigma along the normal and in the face ----------------

def _sticker_markers(truth, world, noise_n, noise_t, *, sigma_n=None, sigma_t=None, sigma=None, seed=5):
    """Sticker observations with a random face normal per marker; noise
    ``noise_n`` along it and ``noise_t`` (per axis) in the face. ``sigma_n`` /
    ``sigma_t`` give the anisotropic weights, ``sigma`` an isotropic one."""
    rng = np.random.default_rng(seed)
    obs = []
    for m, (a, b, X) in world.items():
        n_w = rng.normal(size=3)
        n_w /= np.linalg.norm(n_w)
        for s in (a, b):
            R = truth[s][:3, :3]
            n_s = R.T @ n_w                                          # the normal in the scan's frame
            e = rng.normal(size=3) * noise_t
            e = e - (e @ n_s) * n_s + rng.normal() * noise_n * n_s
            x = apply(np.linalg.inv(truth[s]), X) + e
            obs.append(Observation(s, m, tuple(x), kind="sticker", normal=tuple(n_s), sigma_mm=sigma,
                                   sigma_n_mm=sigma_n, sigma_t_mm=sigma_t))
    return MarkerSet(obs)


def test_anisotropic_weights_improve_poses():
    """Stickers good along their normal (0.03 mm) and poor in the face (0.2 mm):
    weighting them so beats one isotropic sigma (12 stickers per link: each
    gives one precise direction, so a link needs well over 6 of them).

    Anisotropic sticker weights estimate the poses better.
    """
    iso, aniso = [], []
    for seed in range(8):
        ids, centers, truth, world = _chain(n_scans=4, markers_per_link=12, seed=seed)
        kw = dict(noise_n=0.03, noise_t=0.2, seed=100 + seed)
        a = adjust(_scanset(ids), _sticker_markers(truth, world, sigma=0.2, **kw))
        b = adjust(_scanset(ids), _sticker_markers(truth, world, sigma_n=0.03, sigma_t=0.2, **kw))
        iso.append(_max_point_error(a, truth, centers))
        aniso.append(_max_point_error(b, truth, centers))
        assert set(b.classes) == {"markers:sticker:normal", "markers:sticker:tangent"}  # no cones, no edges: not reported
    assert np.mean(aniso) < 0.65 * np.mean(iso)   # 0.50 on these seeds


def test_per_direction_vce_recovers_noise():
    """Variance components per sticker direction recover the noise."""
    ids, centers, truth, world = _chain(n_scans=5, markers_per_link=25, seed=11)
    ms = _sticker_markers(truth, world, 0.03, 0.2, sigma_n=0.06, sigma_t=0.1, seed=12)  # a priori wrong
    res = adjust(_scanset(ids), ms, options=AdjustOptions(variance_components=True))
    n, t = res.classes["markers:sticker:normal"], res.classes["markers:sticker:tangent"]
    assert n.count == t.count == len(ms.observations)
    assert n.dof == len(ms.observations) and t.dof == 2 * len(ms.observations)
    assert 0.06 / np.sqrt(n.weight_scale) == pytest.approx(0.03, rel=0.2)
    assert 0.1 / np.sqrt(t.weight_scale) == pytest.approx(0.2, rel=0.2)

    held = adjust(_scanset(ids), ms, options=AdjustOptions(variance_components=True, fixed_variance=("markers:sticker",)))
    assert held.classes["markers:sticker:normal"].weight_scale == 1.0
    assert held.classes["markers:sticker:tangent"].weight_scale == 1.0
    one = adjust(_scanset(ids), ms, options=AdjustOptions(variance_components=True, fixed_variance=("markers:sticker:normal",)))
    assert one.classes["markers:sticker:normal"].weight_scale == 1.0
    assert 0.1 / np.sqrt(one.classes["markers:sticker:tangent"].weight_scale) == pytest.approx(0.2, rel=0.2)


def test_no_normal_means_isotropic_sticker():
    """Stickers without a normal have an isotropic class."""
    ids, centers, truth, world = _chain(n_scans=3, markers_per_link=4, seed=3)
    plain = [Observation(o.scan, o.marker, o.xyz, kind="sticker", sigma_mm=0.1)
             for o in _markers(truth, world).observations]
    res = adjust(_scanset(ids), MarkerSet(plain))
    assert set(res.classes) == {"markers:sticker"}  # kinds not observed are not reported
    assert res.classes["markers:sticker"].dof == 3 * len(plain)

def test_cones_use_default_isotropic_class():
    """Cones have the default isotropic class."""
    ids, _, truth, world = _chain(n_scans=3, markers_per_link=4, seed=3)
    cones = adjust(_scanset(ids), _markers(truth, world))
    assert set(cones.classes) == {"markers"}


def test_residual_uses_oriented_covariance():
    """Sticker residuals use the oriented covariance."""
    ids, centers, truth, world = _chain(n_scans=3, markers_per_link=4, seed=4)
    res = adjust(_scanset(ids), _sticker_markers(truth, world, 0.03, 0.2, sigma_n=0.03, sigma_t=0.2))
    for o in res.observations:
        n = o.normal
        assert n is not None and np.linalg.norm(n) == pytest.approx(1.0)
        assert o.residual_normal_mm == pytest.approx(float(o.residual_mm @ n))
        assert o.residual_tangent_mm == pytest.approx(float(np.linalg.norm(o.residual_mm - (o.residual_mm @ n) * n)))
        assert o.normalized == pytest.approx(np.hypot(o.residual_normal_mm / 0.03, o.residual_tangent_mm / 0.2))


@pytest.mark.parametrize(("fields", "message"), [
    ({"sigma_n_mm": 0.03, "sigma_t_mm": 0.2}, "normal"),
    ({"normal": (0, 0, 1), "sigma_n_mm": 0.03}, "both"),
    ({"normal": (0, 0, 1), "sigma_n_mm": 0.0, "sigma_t_mm": 0.2}, "sigma_n_mm"),
], ids=["missing-normal", "missing-tangent", "zero-normal-sigma"])
def test_rejects_invalid_sticker_uncertainty(fields, message):
    """Invalid sticker uncertainty is refused."""
    with pytest.raises(ValueError, match=message):
        Observation("s", "m", (0, 0, 0), kind="sticker", **fields)


@pytest.fixture(scope="module")
def adjustment_with_turned_scan():
    ids, centers, truth, world = _chain(n_scans=3, markers_per_link=12, seed=7)
    truth[ids[1]] = make_transform(so3_exp([0.5, -0.3, 0.2]), [0.4, 0.1, -0.2]) @ truth[ids[1]]
    ms = _sticker_markers(truth, world, 0.0, 0.2, sigma_n=1e-4, sigma_t=0.2, seed=8)
    return adjust(_scanset(ids), ms), ids, centers, truth, world


def test_sticker_normals_turn_with_the_scan(adjustment_with_turned_scan):
    res, _, centers, truth, _ = adjustment_with_turned_scan
    assert _max_point_error(res, truth, centers) < 0.01
    for o in res.observations:
        mate = next(p for p in res.observations if p.marker == o.marker and p.scan != o.scan)
        assert abs(float(o.normal @ mate.normal)) == pytest.approx(1.0, abs=1e-6)


def test_chi_squared_partitions_residual(adjustment_with_turned_scan):
    """Chi square partitions the sticker residual."""
    res, ids, _, truth, world = adjustment_with_turned_scan
    t = res.classes["markers:sticker:tangent"]
    assert t.chi2 == pytest.approx(sum(o.residual_tangent_mm**2 for o in res.observations) / 0.2**2, rel=1e-9)
    n = res.classes["markers:sticker:normal"]
    assert n.chi2 == pytest.approx(sum(o.residual_normal_mm**2 for o in res.observations) / 1e-4**2, abs=1e-8)
    noisy = adjust(_scanset(ids), _sticker_markers(truth, world, 0.05, 0.2, sigma_n=0.05, sigma_t=0.2, seed=9))
    t = noisy.classes["markers:sticker:tangent"]   # the normal share stays out of the face's chi²
    assert t.chi2 == pytest.approx(sum(o.residual_tangent_mm**2 for o in noisy.observations) / 0.2**2, rel=1e-6)



def test_holding_cones_keeps_sticker_free():
    """Holding the cones does not hold the stickers."""
    ids, centers, truth, world = _chain(n_scans=5, markers_per_link=25, seed=11)
    st = _sticker_markers(truth, world, 0.03, 0.2, sigma_n=0.06, sigma_t=0.1, seed=12)
    cones = _markers(truth, {k: v for k, v in list(world.items())[:20]}, sigma=0.05, noise=0.03)
    res = adjust(_scanset(ids), MarkerSet(st.observations + cones.observations, sigma_mm=0.05),
                 options=AdjustOptions(variance_components=True, fixed_variance=("markers",)))
    assert res.classes["markers"].weight_scale == 1.0
    assert res.classes["markers:sticker:normal"].weight_scale != 1.0
    assert res.classes["markers:sticker:tangent"].weight_scale != 1.0


def test_anisotropic_residual_reports_sigma():
    """An anisotropic residual reports the sigma it was weighted with."""
    ids, centers, truth, world = _chain(n_scans=3, markers_per_link=6, seed=4)
    ms = _sticker_markers(truth, world, 0.03, 0.2, sigma_n=0.03, sigma_t=0.3, sigma=0.1, seed=5)
    for o in adjust(_scanset(ids), ms).observations:
        assert o.sigma_mm == pytest.approx(np.sqrt((0.03**2 + 2 * 0.3**2) / 3))  # not the unused 0.1


def test_names_undetermined_scans():
    """Not linked, or linked by collinear markers only (a rotation about their line is free): both raise
    UndeterminedScans naming the scans, which the caller may leave out.

    Scans the data do not determine are named.
    """
    from cloudet.register.adjust import UndeterminedScans

    line = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (250.0, 0.0, 0.0)]
    square = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (0.0, 100.0, 0.0), (0.0, 0.0, 100.0)]
    obs = [Observation(s, f"L{k}", x, sigma_mm=0.05) for k, x in enumerate(line) for s in ("s1", "s2")]
    obs += [Observation(s, f"Q{k}", x, sigma_mm=0.05) for k, x in enumerate(square) for s in ("s1", "s3")]
    with pytest.raises(UndeterminedScans) as e:
        adjust(_scanset(["s1", "s2", "s3", "s4"]), MarkerSet(obs))
    assert e.value.scans == ("s4",)  # not linked at all
    with pytest.raises(UndeterminedScans) as e:
        adjust(_scanset(["s1", "s2", "s3"]), MarkerSet(obs))
    assert e.value.scans == ("s2",)  # linked by a line of markers only
    a = adjust(_scanset(["s1", "s2", "s3"], disabled=("s2",)), MarkerSet(obs))
    assert set(a.transforms) == {"s1", "s3"}
