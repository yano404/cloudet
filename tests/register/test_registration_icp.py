"""Pairwise point-to-plane ICP edge (needs open3d)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.scans import Scan, ScanSet  # noqa: E402
from cloudet.register.adjust import adjust  # noqa: E402
from cloudet.core.se3 import information_rank as _rank  # noqa: E402
from cloudet.register.icp import IcpOptions, edge_from_icp, pair_icp  # noqa: E402
from cloudet.core.se3 import apply, make_transform, so3_exp, so3_log  # noqa: E402

BASE = np.array([2500.0, -800.0, 3200.0])


def _scene(rng, n_plane=20000, n_cyl=8000, planes=(0, 1, 2), cylinder=True):
    """Three orthogonal 300 mm patches meeting at BASE, plus a Φ114.3 duct."""
    out = []
    for axis in planes:
        p = rng.uniform(0.0, 300.0, size=(n_plane, 3))
        p[:, axis] = 0.0
        out.append(p)
    if cylinder:
        th = rng.uniform(0.0, 2 * np.pi, n_cyl)
        z = rng.uniform(0.0, 250.0, n_cyl)
        r = 0.5 * 114.3
        out.append(np.c_[150.0 + r * np.cos(th), 150.0 + r * np.sin(th), z])
    return np.vstack(out) + BASE


TRUE = make_transform(so3_exp([4e-4, -3e-4, 5e-4]), [0.4, -0.3, 0.5])


def _pair(noise=0.0, seed=0, **scene):
    rng = np.random.default_rng(seed)
    target = _scene(rng, **scene)
    source_world = _scene(rng, **scene)
    if noise:
        target = target + rng.normal(scale=noise, size=target.shape)
        source_world = source_world + rng.normal(scale=noise, size=source_world.shape)
    source = apply(np.linalg.inv(TRUE), source_world)  # x_target = TRUE @ x_source
    return source, target


def _max_error(T, pts):
    return float(np.max(np.linalg.norm(apply(T, pts) - apply(TRUE, pts), axis=1)))


def test_recovers_transform_far_from_origin():
    source, target = _pair()
    res = pair_icp(source, target)
    assert _max_error(res.transform, source) < 2e-3
    assert res.n_inliers > 0.9 * len(source)
    assert res.sigma_mm == pytest.approx(max(res.rmse_mm, 0.01))
    assert np.allclose(res.information_origin, 0.5 * (source.mean(0) + target.mean(0)))


def test_sensor_floor_bounds_sigma():
    source, target = _pair(planes=(0, 1, 2), cylinder=False)
    res = pair_icp(source, target, options=IcpOptions(sensor_sigma_mm=0.05))
    assert res.rmse_mm < 0.05
    assert res.sigma_mm == pytest.approx(0.05)


def test_robust_kernel_removes_corner_bias():
    source, target = _pair(seed=3)
    plain = pair_icp(source, target, options=IcpOptions(robust_k_mm=None))
    robust = pair_icp(source, target)
    assert robust.n_inliers < robust.n_correspondences
    assert _max_error(robust.transform, source) < 0.2 * _max_error(plain.transform, source)


@pytest.fixture
def noisy_pair_fit():
    source, target = _pair(noise=0.03, seed=1)
    return source, pair_icp(source, target)


def test_noise_sets_sigma_from_rmse(noisy_pair_fit):
    _, result = noisy_pair_fit
    assert 0.03 < result.rmse_mm < 0.06
    assert result.sigma_mm == pytest.approx(result.rmse_mm)


def test_thinning_reduces_information_count(noisy_pair_fit):
    _, result = noisy_pair_fit
    assert result.n_information < result.n_inliers


def test_noisy_pair_recovers_transform(noisy_pair_fit):
    source, result = noisy_pair_fit
    assert _max_error(result.transform, source) < 0.01


def test_information_rank_follows_geometry():
    source, target = _pair()
    assert _rank(pair_icp(source, target).information) == 6
    source, target = _pair(planes=(2,), cylinder=False)
    assert _rank(pair_icp(source, target).information) == 3  # one plane: tz, rx, ry


def test_edge_feeds_the_joint_adjustment():
    source, target = _pair(seed=2)
    edge = edge_from_icp("scan_2", "scan_1", pair_icp(source, target))
    scans = ScanSet([Scan("scan_1", "a.ply", fixed=True), Scan("scan_2", "b.ply")])
    res = adjust(scans, None, [edge])
    assert _max_error(res.transforms["scan_2"], source) < 2e-3


def _rot_std(H):
    return float(np.sqrt(np.max(np.linalg.eigvalsh(np.linalg.inv(H)[:3, :3]))))


def _wavy(points, amplitude, wavelength, seed):
    """Smooth error along each patch normal (the three planes of _scene)."""
    rng = np.random.default_rng(seed)
    out = points.copy()
    rel = points - BASE
    for axis in range(3):
        on = np.abs(rel[:, axis]) < 0.1
        u, v = [a for a in range(3) if a != axis]
        ph = rng.uniform(0, 2 * np.pi, 2)
        out[on, axis] += amplitude * np.sin(2 * np.pi * rel[on, u] / wavelength + ph[0]) * np.sin(
            2 * np.pi * rel[on, v] / wavelength + ph[1]
        )
    return out


def test_block_information_matches_iid_noise():
    source, target = _pair(noise=0.03, seed=4, cylinder=False)
    iid = pair_icp(source, target)
    blk = pair_icp(source, target, options=IcpOptions(icp_block_mm=50.0))
    assert blk.n_blocks > 20
    assert np.allclose(blk.transform, iid.transform)
    ratio = _rot_std(blk.information) / _rot_std(iid.information)
    assert 1.0 <= ratio < 2.0


def _rot_error(T):
    return float(np.linalg.norm(so3_log(T[:3, :3] @ TRUE[:3, :3].T)))


def test_blocks_see_suboverlap_errors():
    """Blocks see errors shorter than the overlap."""
    source, target = _pair(noise=0.01, seed=5, cylinder=False)
    target = _wavy(target, amplitude=0.05, wavelength=300.0, seed=100)
    iid = pair_icp(source, target)
    blk = pair_icp(source, target, options=IcpOptions(icp_block_mm=50.0))
    assert _rot_std(blk.information) > 5 * _rot_std(iid.information)
    assert _rot_error(blk.transform) < 2 * _rot_std(blk.information)


def test_long_errors_need_the_given_sigma():
    source, target = _pair(noise=0.01, seed=7, cylinder=False)
    target = _wavy(target, amplitude=0.05, wavelength=600.0, seed=102)
    blk = pair_icp(source, target, options=IcpOptions(icp_block_mm=50.0))
    err = _rot_error(blk.transform)
    assert err > 3 * _rot_std(blk.information)  # a tilt of the whole patch hides in the transform
    both = pair_icp(source, target, options=IcpOptions(icp_block_mm=50.0, icp_shared_sigma_mm=0.03))
    assert err < 2 * _rot_std(both.information)


def test_shared_sigma_matches_pair_option():
    """With shared sigma matches pair icp option."""
    source, target = _pair(noise=0.01, seed=7, cylinder=False)
    blk = pair_icp(source, target, options=IcpOptions(icp_block_mm=50.0))
    both = pair_icp(source, target, options=IcpOptions(icp_block_mm=50.0, icp_shared_sigma_mm=0.03))
    tol = 1e-6 * np.abs(both.information).max()
    assert np.allclose(blk.with_shared_sigma(0.03), both.information, rtol=1e-6, atol=tol)
    edge = edge_from_icp("a", "b", blk, information=blk.with_shared_sigma(0.03))
    assert np.allclose(edge.information, both.information, rtol=1e-6, atol=tol)


def test_long_sigma_preserves_free_axes():
    """Long sigma keeps unconstrained directions free."""
    source, target = _pair(planes=(2,), cylinder=False)
    res = pair_icp(source, target, options=IcpOptions(icp_block_mm=50.0, icp_shared_sigma_mm=0.03))
    assert _rank(res.information) == 3


@pytest.mark.parametrize("kw", [{"icp_block_mm": 0.0}, {"icp_shared_sigma_mm": -1.0}])
def test_correlated_options_must_be_positive(kw):
    source, target = _pair()
    with pytest.raises(ValueError, match=next(iter(kw))):
        pair_icp(source, target, options=IcpOptions(**kw))


def test_no_overlap_is_an_error():
    source, target = _pair()
    with pytest.raises(ValueError, match="correspondences"):
        pair_icp(source + 500.0, target)
