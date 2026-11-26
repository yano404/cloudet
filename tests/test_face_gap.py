"""One picked face and the shown scans' points on it (design notes §8, v2.1; computation)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.fit.picking import PickParams
from cloudet.registration.face_gap import (
    CropCache,
    legend_rows,
    moving_median,
    pick_face,
    point_section,
    read_crop,
    reference_points,
    scan_gap,
    step_line,
    thin,
    words,
)

DOWN = np.array([0.0, 0.0, -1.0])  # a camera above, looking down
NORTH = np.array([0.0, 1.0, 0.0])


def _plane(rng, n, size=300.0, noise=0.01, z=0.0):
    xy = rng.uniform(-size / 2, size / 2, (n, 2))
    return np.c_[xy, z + rng.normal(0, noise, n)]


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(11)
    S = _plane(rng, 200_000)
    par = _plane(rng, 150_000, z=0.4)  # +400 µm, parallel
    tilt = _plane(rng, 150_000)
    tilt[:, 2] += 2e-4 * tilt[:, 1]  # 200 µrad about u
    step = _plane(rng, 150_000)
    step[step[:, 0] > 50.0, 2] += 0.4  # a 400 µm step at u = 50
    face = pick_face(S, np.arange(len(S)), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")
    return S, {"par": par, "tilt": tilt, "step": step}, face


def _gap(face, pts, name):
    return scan_gap(face, pts, np.arange(len(pts)), scan=name)


def test_parallel_tilt_and_step_come_back(scene):
    _S, s, face = scene
    assert face.n == pytest.approx([0, 0, 1], abs=1e-4) and face.u == pytest.approx([1, 0, 0], abs=1e-4)
    assert face.n_points > 150_000 and len(face.bins_i) > 3000
    par = _gap(face, s["par"], "par")
    assert par.summary["median_um"] == pytest.approx(400.0, abs=3.0) and par.summary["words"] == "in front (nearer)"
    assert par.summary["spread_um"] < 10.0
    tilt = _gap(face, s["tilt"], "tilt")
    assert tilt.summary["tilt_v_urad"] == pytest.approx(200.0, abs=5.0) and abs(tilt.summary["tilt_u_urad"]) < 5.0
    step = _gap(face, s["step"], "step")
    sec = point_section(face, [step], along="u", at_mm=0.0)
    gs, gm = sec.smooth["step"]
    assert np.nanmedian(gm[gs < 40]) == pytest.approx(0.0, abs=5.0)
    assert np.nanmedian(gm[gs > 60]) == pytest.approx(400.0, abs=5.0)


def test_every_picture_comes_from_the_same_points(scene):
    """The zoomed view draws each scan's points (u, v, h); the section's points are those of them
    near its line, its lines their moving median; the bins' medians and the legend's number (the
    median of the gaps to S in the same bins) come from the same points."""
    S, s, face = scene
    g = _gap(face, s["step"], "step")
    ref = reference_points(face, S, np.arange(len(S)))
    np.testing.assert_array_equal(g.d, g.h - face.h)
    assert g.summary["median_um"] == pytest.approx(float(np.median(g.d[g.has])) * 1e3)
    for along, at in (("u", -12.3), ("u", 0.0), ("v", 31.0)):
        sec = point_section(face, [ref, g], along=along, at_mm=at, band_mm=1.0, smooth_mm=5.0)
        a, c = (1, 0) if along == "u" else (0, 1)
        for x in (ref, g):
            m = np.abs(x.uvh[:, a] - at) <= 1.0
            np.testing.assert_array_equal(sec.points[x.scan][0], x.uvh[m, c])
            np.testing.assert_array_equal(sec.points[x.scan][1], x.uvh[m, 2] * 1e3)
            gs, gm = sec.smooth[x.scan]
            ss, hh = sec.points[x.scan]
            k = int(np.flatnonzero(np.isfinite(gm))[len(gm) // 3])
            w = (ss >= gs[k] - 2.5) & (ss <= gs[k] + 2.5)
            assert gm[k] == pytest.approx(float(np.median(hh[w])))
    # one bin's median is the median of its points
    q = int(np.flatnonzero(g.has)[0])
    b = face.bin_mm
    inb = (np.floor(g.uvh[:, 0] / b) == face.bins_i[q]) & (np.floor(g.uvh[:, 1] / b) == face.bins_j[q])
    assert g.h[q] == pytest.approx(float(np.median(g.uvh[inb, 2])))


def test_the_reference_scans_own_points_show_how_far_they_lie_from_the_plane():
    """S's points are chosen as every other scan's; their heights keep S's unevenness (here a
    150 µm bump on a part of the face), which the gaps of the others do not show."""
    rng = np.random.default_rng(16)
    S = _plane(rng, 200_000)
    bump = (S[:, 0] > 40) & (S[:, 0] < 80)
    S[bump, 2] += 0.15
    face = pick_face(S, np.arange(len(S)), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")
    ref = reference_points(face, S, np.arange(len(S)))
    assert ref.reference and ref.scan == "S" and ref.summary["n_points"] > 0.9 * len(S)
    sec = point_section(face, [ref], along="u", at_mm=0.0, band_mm=2.0)
    gs, gm = sec.smooth["S"]
    on, off = gm[(gs > 50) & (gs < 70)], gm[((gs > 20) & (gs < 35)) | ((gs > 85) & (gs < 100))]  # both sides
    assert np.nanmedian(on) - np.nanmedian(off) == pytest.approx(150.0, abs=10.0)
    assert ref.summary["mad_um"] > 10.0  # more than the 10 µm noise: the bump spreads the heights
    flat = reference_points(*(lambda P: (pick_face(P, np.arange(len(P)), [0, 0, 0], DOWN, NORTH, PickParams(),
                                                   scan="S"), P, np.arange(len(P))))(_plane(rng, 200_000)))
    assert flat.summary["mad_um"] == pytest.approx(10.0, abs=1.5)
    rows = legend_rows(face, [ref, _gap(face, S + [0, 0, 0.3], "s")])
    assert rows[0][0] == "S" and f"mad {ref.summary['mad_um']:.0f} µm" in rows[0][1]
    assert "median of its gaps to S in the same 5 mm bins" in rows[1][1]


def test_moving_median_and_thinning():
    s = np.arange(0.0, 100.0, 0.1)
    h = np.where(s < 50, 0.0, 400.0)
    gs, gm = moving_median(s, h, 5.0)
    assert np.all(gm[gs < 47] == 0.0) and np.all(gm[gs > 53] == 400.0)
    gs, gm = moving_median(np.array([0.0, 1.0, 50.0]), np.zeros(3), 5.0, min_points=2)
    assert np.isfinite(gm[gs == 0.0]).all() and np.isnan(gm[gs == 50.0]).all()
    a = thin(1_000_000, 300_000, "scan_8")
    assert len(a) == 300_000 and np.all(np.diff(a) > 0)
    np.testing.assert_array_equal(a, thin(1_000_000, 300_000, "scan_8"))
    np.testing.assert_array_equal(thin(10, 300_000, "x"), np.arange(10))


def test_the_camera_on_the_other_side_turns_the_sign_and_the_words(scene):
    S, s, face = scene
    below = pick_face(S, np.arange(len(S)), [0, 0, 0], -DOWN, NORTH, PickParams(), scan="S")
    assert below.n == pytest.approx([0, 0, -1], abs=1e-4)
    a, b = _gap(face, s["par"], "par"), _gap(below, s["par"], "par")
    assert b.summary["median_um"] == pytest.approx(-a.summary["median_um"], abs=1.0)
    assert a.summary["words"] != b.summary["words"] and b.summary["words"] == words(-1.0)


def test_adding_a_scan_leaves_the_others_as_they_are(scene):
    _S, s, face = scene
    one = point_section(face, [_gap(face, s["par"], "par")], along="u", at_mm=10.0)
    two = point_section(face, [_gap(face, s["par"], "par"), _gap(face, s["tilt"], "tilt")], along="u", at_mm=10.0)
    for k in (0, 1):
        np.testing.assert_array_equal(one.points["par"][k], two.points["par"][k])
        np.testing.assert_array_equal(one.smooth["par"][k], two.smooth["par"][k])


def test_a_crossing_wall_is_not_counted_and_a_scan_off_the_face_says_so(scene):
    rng = np.random.default_rng(12)
    _S, s, face = scene
    wall = np.c_[rng.normal(0, 0.01, 150_000), rng.uniform(-150, 150, 150_000), rng.uniform(0, 100, 150_000)]
    g = _gap(face, np.vstack([s["par"][::5], wall]), "w")
    near = g.has & (np.abs((face.bins_i + 0.5) * face.bin_mm) < 10)
    assert np.all(np.abs(g.d[near] * 1e3 - 400.0) < 30.0)
    off = _gap(face, _plane(rng, 1000, z=50.0), "off")
    assert off.summary["n_bins"] == 0 and off.summary["note"] == "this scan does not see this face"


def test_too_small_a_pick_is_refused():
    rng = np.random.default_rng(13)
    with pytest.raises(ValueError, match="could not extract a face"):
        pick_face(_plane(rng, 300), np.arange(300), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")


def test_the_crop_reads_only_the_cube_and_keeps_vertex_numbers(tmp_path):
    rng = np.random.default_rng(14)
    pts = rng.uniform(-3000, 3000, (400_000, 3))
    write_ply_xyz(tmp_path / "c.ply", pts)
    T = np.eye(4)
    T[:3, 3] = [100.0, 0.0, 0.0]  # registered = file + 100 mm in x
    c = read_crop(tmp_path / "c.ply", "s", T, [600.0, 0.0, 0.0], 1500.0)
    reg = pts + [100.0, 0.0, 0.0]
    want = np.flatnonzero(np.all(np.abs(reg - [600.0, 0.0, 0.0]) <= 750.0, axis=1))
    np.testing.assert_array_equal(c.index, want)
    np.testing.assert_array_equal(c.points, pts[want])
    assert c.holds([700.0, 100.0, 0.0]) and not c.holds([1000.0, 0.0, 0.0])


def test_the_cache_reuses_a_crop_and_drops_the_oldest(tmp_path, monkeypatch):
    rng = np.random.default_rng(15)
    write_ply_xyz(tmp_path / "c.ply", rng.uniform(-3000, 3000, (200_000, 3)))
    import cloudet.registration.pair_diff as pd

    monkeypatch.setattr(pd, "_source_path", lambda root, scan: tmp_path / "c.ply")
    cache = CropCache(max_points=5_000)
    a = cache.get(tmp_path, "s", np.eye(4), [0, 0, 0])
    assert cache.get(tmp_path, "s", np.eye(4), [100, 0, 0]) is a
    cache.begin()  # a new computation: the first crop is no longer in use
    b = cache.get(tmp_path, "s", np.eye(4), [2000, 0, 0])
    assert b is not a and cache.points() == len(b.points)  # the first went: over the cap


def test_stepping_the_line_stays_on_the_range(scene):
    _S, _s, face = scene
    top = (face.bins_j.max() + 1) * face.bin_mm
    assert step_line(face, "u", 0.3, 1) == pytest.approx(5.3) and step_line(face, "u", top - 1, 1) == top
    assert step_line(face, "v", 0.0, -1) == -5.0


def _counting_cache(tmp_path, monkeypatch, scans, max_points):
    """A cache over identical PLY files (one per scan) that counts the reads."""
    import cloudet.registration.face_gap as fg
    import cloudet.registration.pair_diff as pd

    rng = np.random.default_rng(21)
    for sc in scans:
        write_ply_xyz(tmp_path / f"{sc}.ply", rng.uniform(-3000, 3000, (100_000, 3)))
    monkeypatch.setattr(pd, "_source_path", lambda root, scan: tmp_path / f"{scan}.ply")
    reads = []
    real = fg.read_crop
    monkeypatch.setattr(fg, "read_crop", lambda *a, **k: reads.append(a[1]) or real(*a, **k))
    return CropCache(max_points=max_points), reads


def test_crops_in_use_are_never_dropped(tmp_path, monkeypatch):
    """Four scans over the cap: the second computation at the same place reads nothing again."""
    scans = ["s1", "s2", "s3", "s4"]
    cache, reads = _counting_cache(tmp_path, monkeypatch, scans, max_points=3_000)
    for _round in range(2):
        cache.begin()
        crops = [cache.get(tmp_path, sc, np.eye(4), [0, 0, 0]) for sc in scans]
        assert all(c.points.size for c in crops)
    assert reads == scans  # each read once


def test_a_crop_is_reused_only_with_the_same_file_and_transform_and_holding_the_whole_face(tmp_path, monkeypatch):
    cache, reads = _counting_cache(tmp_path, monkeypatch, ["s"], max_points=10_000_000)
    T = np.eye(4)
    left = cache.get(tmp_path, "s", T, [-370.0, 0, 0])  # left by an earlier pick
    face_box = (np.array([-705.0, -50, -3]), np.array([700.0, 50, 3]))
    c = cache.get(tmp_path, "s", T, need=face_box)
    assert c is not left and c.covers(*face_box) and len(reads) == 2  # the old one does not hold the face
    assert cache.get(tmp_path, "s", T, need=face_box) is c and len(reads) == 2
    T2 = T.copy()
    T2[0, 3] = 0.5  # a new adjustment
    assert cache.get(tmp_path, "s", T2, need=face_box) is not c and len(reads) == 3


def test_another_scan_sees_the_whole_face_whatever_was_read_before(tmp_path, monkeypatch):
    """The gap of s is the same with a fresh crop and after an earlier pick left s's crop off-centre."""
    import cloudet.registration.pair_diff as pd
    from cloudet.registration.face_gap import face_gap_project

    rng = np.random.default_rng(22)
    S = _plane(rng, 1_200_000, size=1000.0)  # to ±500 mm: the earlier crop of s (to +380) misses a part
    s = _plane(rng, 600_000, size=1000.0, z=0.4)
    write_ply_xyz(tmp_path / "ref.ply", S)  # (the file system may ignore case: not "S" and "s")
    write_ply_xyz(tmp_path / "other.ply", s)
    monkeypatch.setattr(pd, "_source_path", lambda root, scan: tmp_path / f"{scan}.ply")
    import cloudet.project.store as store
    import cloudet.registration.propagate as prop

    pose = prop.PoseCovariance(np.eye(12) * 1e-8, np.zeros(3), {"ref": 0, "other": 6},
                               {"ref": np.eye(4), "other": np.eye(4)})
    monkeypatch.setattr(prop, "load_pose_covariance", lambda root: pose)
    monkeypatch.setattr(store, "load_settings", lambda root: store.CloudetSettings())
    face, gaps, _info = face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["other"])
    assert list(gaps) == ["ref", "other"] and gaps["ref"].reference and gaps["ref"].summary["n_points"] > 0
    fresh = gaps["other"]
    cache = CropCache()
    cache.get(tmp_path, "other", np.eye(4), [-370.0, 0, 0])  # an earlier pick's crop of s
    again = face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["other"], cache=cache)[1]["other"]
    assert again.summary["n_bins"] == fresh.summary["n_bins"] > 1000


def _pose_ab():
    from cloudet.registration.propagate import PoseCovariance

    rng = np.random.default_rng(23)
    A = rng.normal(size=(12, 12)) * 1e-4
    return PoseCovariance(A @ A.T, np.zeros(3), {"a": 0, "b": 6}, {"a": np.eye(4), "b": np.eye(4)})


def test_the_tilt_sigma_is_the_full_formula_with_memory_linear_in_the_bins():
    import tracemalloc

    from cloudet.registration.pair_diff import gap_summary
    from cloudet.registration.propagate import scan_block

    pose = _pose_ab()
    rng = np.random.default_rng(24)
    i, j = np.meshgrid(np.arange(-15, 15), np.arange(-15, 15))
    i, j = i.ravel(), j.ravel()
    d = 1e-4 * i + 2e-5 * j  # an exact plane: the robust fit keeps every bin
    args = dict(a="a", b="b", pose=pose, delta_mm=0.05, block_mm=50.0, n_points_b=1)
    o, n, u, v = np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    s = gap_summary(d, i, j, 5.0, o, n, u, v, **args)
    # the N × N form it replaces
    cu, cv = (i + 0.5) * 5.0, (j + 0.5) * 5.0
    X = np.c_[np.ones(len(d)), cu - cu.mean(), cv - cv.mean()]
    L = np.linalg.pinv(X)
    P3 = o + cu[:, None] * u + cv[:, None] * v
    J = np.array([np.r_[np.cross(p, n), n] for p in P3])
    Q = scan_block(pose, "a", "a") + scan_block(pose, "b", "b") - scan_block(pose, "a", "b") - scan_block(pose, "b", "a")
    Cd = J @ Q @ J.T
    cell = np.floor(np.c_[cu, cv] / 50.0).astype(int)
    same = np.all(cell[:, None, :] == cell[None, :, :], axis=2)
    for name, M in (("tilt_sigma_urad", Cd), ("tilt_sigma_delta_urad", Cd + 2 * 0.05 ** 2 * same)):
        want = np.sqrt(np.linalg.eigvalsh((L @ M @ L.T)[1:, 1:]).max()) * 1e6
        assert s[name] == pytest.approx(want, rel=1e-9)
    # 40 000 bins (a 1 m face): well under the 12.8 GB an N × N float64 would take
    i, j = np.meshgrid(np.arange(-100, 100), np.arange(-100, 100))
    i, j = i.ravel(), j.ravel()
    d = rng.normal(0, 0.05, len(i))
    tracemalloc.start()
    gap_summary(d, i, j, 5.0, o, n, u, v, **args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 200e6
