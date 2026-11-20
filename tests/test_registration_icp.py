"""Pairwise point-to-plane ICP edge (needs open3d)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.registration import Scan, ScanSet  # noqa: E402
from cloudet.registration.adjust import _rank, adjust  # noqa: E402
from cloudet.registration.icp import pair_icp  # noqa: E402
from cloudet.registration.se3 import apply, make_transform, so3_exp  # noqa: E402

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
    res = pair_icp(source, target, sensor_sigma_mm=0.05)
    assert res.rmse_mm < 0.05
    assert res.sigma_mm == pytest.approx(0.05)


def test_robust_kernel_removes_corner_bias():
    source, target = _pair(seed=3)
    plain = pair_icp(source, target, robust_k_mm=None)
    robust = pair_icp(source, target)
    assert robust.n_inliers < robust.n_correspondences
    assert _max_error(robust.transform, source) < 0.2 * _max_error(plain.transform, source)


def test_noise_sets_sigma_and_thinning_reduces_count():
    source, target = _pair(noise=0.03, seed=1)
    res = pair_icp(source, target)
    assert 0.03 < res.rmse_mm < 0.06
    assert res.sigma_mm == pytest.approx(res.rmse_mm)
    assert res.n_information < res.n_inliers
    assert _max_error(res.transform, source) < 0.01


def test_information_rank_follows_geometry():
    source, target = _pair()
    assert _rank(pair_icp(source, target).information) == 6
    source, target = _pair(planes=(2,), cylinder=False)
    assert _rank(pair_icp(source, target).information) == 3  # one plane: tz, rx, ry


def test_edge_feeds_the_joint_adjustment():
    source, target = _pair(seed=2)
    edge = pair_icp(source, target).to_edge("scan_2", "scan_1")
    scans = ScanSet([Scan("scan_1", "a.ply", fixed=True), Scan("scan_2", "b.ply")])
    res = adjust(scans, None, [edge])
    assert _max_error(res.transforms["scan_2"], source) < 2e-3


def test_no_overlap_is_an_error():
    source, target = _pair()
    with pytest.raises(ValueError, match="correspondences"):
        pair_icp(source + 500.0, target)
