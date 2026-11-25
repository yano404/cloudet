"""The gap between two registered scans' surfaces at a place (design notes §9)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.registration.faces import FacePlane
from cloudet.registration.pair_diff import Datum, find_datum, pair_difference, section, words
from cloudet.registration.propagate import PoseCovariance

DOWN = np.array([0.0, 0.0, -1.0])  # a camera above, looking down
NORTH = np.array([0.0, 1.0, 0.0])  # its up on the screen


def _plane(rng, n, size=300.0, noise=0.01, z=0.0):
    xy = rng.uniform(-size / 2, size / 2, (n, 2))
    return np.c_[xy, z + rng.normal(0, noise, n)]


def _datum(pts, scan="a"):
    return Datum(scan, "mark", "G0", 0, np.array([0.0, 0.0, 1.0]), pts.mean(axis=0), pts, 10.0, "ok", "f")


def _pose():
    C = np.zeros((12, 12))
    C[:6, :6] = C[6:, 6:] = np.eye(6) * 1e-8
    return PoseCovariance(C, np.zeros(3), {"a": 0, "b": 6}, {"a": np.eye(4), "b": np.eye(4)})


def test_a_parallel_gap_and_its_sign_come_back_with_the_camera():
    """B 400 µm above A: seen from above, B is in front (+400); seen from below, behind (−400)."""
    rng = np.random.default_rng(1)
    a, b = _plane(rng, 200_000), _plane(rng, 200_000, z=0.4)
    top = pair_difference(_datum(a), b, [0, 0, 0], DOWN, NORTH, b="b", pose=_pose())
    s = top.summary
    assert s["median_um"] == pytest.approx(400.0, abs=3.0) and s["n_bins"] > 2000
    assert s["words"] == words(400.0) == "B in front of A (nearer to you)"
    assert top.n == pytest.approx([0, 0, 1]) and top.u == pytest.approx([1, 0, 0]) and top.v == pytest.approx([0, 1, 0])
    below = pair_difference(_datum(a), b, [0, 0, 0], -DOWN, NORTH, b="b", pose=_pose())
    assert below.summary["median_um"] == pytest.approx(-400.0, abs=3.0)
    assert below.summary["words"] == "B behind A (farther from you)" and below.n == pytest.approx([0, 0, -1])
    assert s["sigma_um"] > 0 and s["sigma_delta_um"] > s["sigma_um"]


def test_a_tilt_comes_back():
    """B turned 200 µrad about x: d grows 0.2 µm per mm along v."""
    rng = np.random.default_rng(2)
    a = _plane(rng, 200_000)
    b = _plane(rng, 200_000)
    b[:, 2] += 2e-4 * b[:, 1]
    r = pair_difference(_datum(a), b, [0, 0, 0], DOWN, NORTH, b="b", pose=_pose())
    assert r.summary["tilt_urad"] == pytest.approx(200.0, abs=5.0)
    assert r.summary["tilt_v_urad"] == pytest.approx(200.0, abs=5.0) and abs(r.summary["tilt_u_urad"]) < 5.0
    assert r.summary["tilt_sigma_delta_urad"] > r.summary["tilt_sigma_urad"] > 0


def test_the_map_is_the_gap_between_the_section_lines_bin_by_bin():
    rng = np.random.default_rng(3)
    a = _plane(rng, 150_000)
    b = _plane(rng, 150_000, z=0.25)
    b[:, 2] += 0.1 * np.sin(b[:, 0] / 20.0)
    r = pair_difference(_datum(a), b, [0, 0, 0], DOWN, NORTH, b="b")
    for j in (-5, 0, 7):
        sec = section(r, row=j)
        sel = r.bins_j == j
        order = np.argsort(r.bins_i[sel])
        np.testing.assert_array_equal(sec.gap_um, r.d[sel][order] * 1e3)  # the map's values, the same numbers
        np.testing.assert_allclose(sec.h_b - sec.h_a, sec.gap_um, atol=1e-9)  # the gap between the two lines
        assert np.all(np.floor(sec.b_s / r.bin_mm) >= r.bins_i[sel].min())  # the bins' own points
    col = section(r, col=3)
    assert col.along == "v" and np.isfinite(col.d_median_um)


def test_a_wall_crossing_the_datum_does_not_count_and_a_place_a_does_not_see_is_said(tmp_path):
    rng = np.random.default_rng(4)
    a = _plane(rng, 150_000)
    floor_b = _plane(rng, 20_000, z=0.4)
    wall = np.c_[rng.normal(0, 0.01, 150_000), rng.uniform(-150, 150, 150_000), rng.uniform(0, 100, 150_000)]
    r = pair_difference(_datum(a), np.vstack([floor_b, wall]), [0, 0, 0], DOWN, NORTH, b="b")
    assert r.summary["median_um"] == pytest.approx(400.0, abs=5.0)
    near_wall = r.has & (np.abs((r.bins_i + 0.5) * r.bin_mm) < 10)
    assert np.all(np.abs(r.d[near_wall] * 1e3 - 400.0) < 30.0)
    with pytest.raises(ValueError, match="A does not see this place"):
        find_datum(tmp_path, "a", [1000.0, 0, 0], transforms={"a": np.eye(4)}, cloud_a=a, planes=[])
    nothing = pair_difference(_datum(a), _plane(rng, 1000, z=50.0), [0, 0, 0], DOWN, NORTH, b="b")
    assert nothing.summary["n_bins"] == 0 and "B does not see this face" in nothing.summary["note"]


def test_swapping_a_and_b_nearly_reverses_the_gap():
    rng = np.random.default_rng(5)
    a, b = _plane(rng, 150_000), _plane(rng, 150_000, z=0.4)
    ab = pair_difference(_datum(a), b, [0, 0, 0], DOWN, NORTH, b="b")
    ba = pair_difference(_datum(b, scan="b"), a, [0, 0, 0.4], DOWN, NORTH, b="a")
    assert ba.summary["median_um"] == pytest.approx(-ab.summary["median_um"], abs=5.0)


def test_the_datum_is_a_s_mark_plane_there_else_one_fitted_there(tmp_path):
    rng = np.random.default_rng(6)
    cloud = np.vstack([_plane(rng, 60_000), _plane(rng, 20_000, z=40.0, size=60.0) + [400, 0, 0]])
    inl = np.arange(60_000)
    np.save(tmp_path / "p0.npy", inl)
    corners = np.array([[-150, -150, 0], [150, -150, 0], [150, 150, 0], [-150, 150, 0]], float)
    mark = {"plane": FacePlane("a", "G3", 0, np.array([0, 0, 1.0]), np.zeros(3), corners, 60_000, 0.01),
            "indices": tmp_path / "p0.npy", "mad_um": 10.0, "status": "ok", "fingerprint": "abc"}
    T = np.eye(4)
    T[:3, 3] = [10.0, 0, 0]  # registered = exported + 10 mm in x
    d = find_datum(tmp_path, "a", [10.0, 0, 0], transforms={"a": T}, cloud_a=cloud, planes=[mark])
    assert d.source == "mark" and d.label == "a/G3/p0" and len(d.points) == 60_000
    assert d.points[:, 0].mean() == pytest.approx(cloud[:60_000, 0].mean() + 10.0)
    fit = find_datum(tmp_path, "a", [410.0, 0, 40.0], transforms={"a": T}, cloud_a=cloud, planes=[mark])
    assert fit.source == "fit" and abs(fit.normal[2]) > 0.99 and len(fit.points) > 1000
