"""One picked face and the shown scans' points on it."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.core.picking import PickParams
from cloudet.register.face_gap import (
    CropCache,
    band_points,
    legend_rows,
    moving_median,
    pick_face,
    point_section,
    compare_scans,
    read_crop,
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
    global _SCENE_S
    _SCENE_S = S
    return S, {"par": par, "tilt": tilt, "step": step}, face


_SCENE_S = None


def _pair(face, S, pts, name):
    """S and another scan compared (every scan alike: each one's d is its height minus the other's), from
    their band points over the face. Returns (the other's Gap, S's Gap)."""
    us, ids = band_points(face, S, np.arange(len(S)))
    uo, io = band_points(face, pts, np.arange(len(pts)))
    _f, gaps = compare_scans(face, {"S": (us, ids, "band", None), name: (uo, io, "band", None)})
    return gaps[name], gaps["S"]


def _gap(face, pts, name, S=None):
    return _pair(face, _SCENE_S if S is None else S, pts, name)[0]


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
    median of d over the bins) come from the same points."""
    S, s, face = scene
    g, ref = _pair(face, S, s["step"], "step")
    both = np.isfinite(g.h) & np.isfinite(ref.h)
    np.testing.assert_array_equal(g.d[both], (g.h - ref.h)[both])  # two scans: d is the one minus the other
    np.testing.assert_array_equal(ref.d[both], -g.d[both])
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


def test_face_gap_picture_data_uses_the_export_header(scene, tmp_path):
    import json

    from cloudet.register.face_gap import save_pictures

    S, scans, face = scene
    step, ref = _pair(face, S, scans["step"], "step")
    paths = save_pictures(face, [ref, step], tmp_path, colours={"S": "blue", "step": "orange"}, shown_points=400)
    exported = json.loads(paths[-1].read_bytes())
    assert exported["format"] == "cloudet.export.face_gap"
    assert exported["body"]["scan"] == "S"
    assert exported["body"]["scans"]["step"]["median_um"] == step.summary["median_um"]


def test_a_scans_own_points_show_its_unevenness_and_the_legend_says_what_d_is():
    """A scan's points keep its own unevenness (here a 150 µm bump on a part of the face) in its
    section; the legend gives each scan's d (its height minus the other scans' median) with its bins,
    and its one-to-one gaps on hovering."""
    from cloudet.register.face_gap import legend_entries

    rng = np.random.default_rng(16)
    S = _plane(rng, 200_000)
    bump = (S[:, 0] > 40) & (S[:, 0] < 80)
    S[bump, 2] += 0.15
    face = pick_face(S, np.arange(len(S)), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")
    s_gap, ref = _pair(face, S, S + [0, 0, 0.3], "s")
    sec = point_section(face, [ref], along="u", at_mm=0.0, band_mm=2.0)
    gs, gm = sec.smooth["S"]
    on, off = gm[(gs > 50) & (gs < 70)], gm[((gs > 20) & (gs < 35)) | ((gs > 85) & (gs < 100))]  # both sides
    assert np.nanmedian(on) - np.nanmedian(off) == pytest.approx(150.0, abs=10.0)
    assert s_gap.summary["median_um"] == pytest.approx(300.0, abs=5.0)
    assert ref.summary["median_um"] == pytest.approx(-300.0, abs=5.0)  # the same gap, seen from S
    rows = legend_rows(face, [ref, s_gap])
    assert rows[0][0] == "S" and "median of its gaps to the other scans" in rows[1][1] and "vs S +300 µm" in rows[1][1]
    entries, unseen = legend_entries(face, [ref, s_gap])
    assert unseen == [] and [e.scan for e in entries] == ["S", "s"]
    m = s_gap.summary["median_um"]
    assert entries[1].short.startswith(f"{m:+.0f} µm in front · {s_gap.summary['n_bins']:,} bins")
    assert "vs S: +300 µm" in entries[1].detail and "minus the median of the other scans' heights" in entries[1].detail


def test_the_planes_spacing_is_round_and_readable():
    from cloudet.register.face_gap import PLANE_STEPS_UM, plane_step_um

    assert plane_step_um(-600, 200, 100, 600) == 100.0  # 8 intervals over the heights
    assert plane_step_um(-600, 200, 30, 600) == 200.0  # 100 µm × 30 = 3 mm: too close on a 600 mm face
    assert plane_step_um(-40, 30, 1000, 300) == 10.0
    assert plane_step_um(-1e6, 0, 100, 600) == PLANE_STEPS_UM[-1]
    for lo, hi, k in ((-600, 200, 100), (-50, 400, 1000), (-3000, 10, 10)):
        st = plane_step_um(lo, hi, k, 500)
        assert st in PLANE_STEPS_UM and (max(hi, 0) - min(lo, 0)) / st <= 8 or st == PLANE_STEPS_UM[-1]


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
    assert c.points.dtype == np.float32 and c.via == "file"
    np.testing.assert_allclose(c.exported(), pts[want], rtol=0, atol=1e-4)  # float32 about the centre: < 0.1 µm
    np.testing.assert_allclose(c.registered(T), reg[want], rtol=0, atol=1e-4)
    assert c.holds([700.0, 100.0, 0.0]) and not c.holds([1000.0, 0.0, 0.0])


def test_the_block_cache_gives_the_same_crop_as_the_file(tmp_path):
    from cloudet.data.block_cache import blocks_dir, build_blocks, load_blocks

    rng = np.random.default_rng(31)
    pts = rng.uniform(-1200, 1800, (300_000, 3))
    path = tmp_path / "c.ply"
    write_ply_xyz(path, pts)
    assert load_blocks(tmp_path, "s", path) is None
    assert not (blocks_dir(tmp_path, "s").parent / "cloud_identity.json").exists()  # nothing hashed or written
    b = build_blocks(tmp_path, "s", path, chunk=70_000)
    assert b is not None and b.n_points == len(pts) and b.block_mm == 250.0
    assert np.all(np.diff(b.keys) > 0) and b.counts.sum() == len(pts)
    # every point once, in its block, in vertex order within a block
    assert np.array_equal(np.sort(np.asarray(b.index)), np.arange(len(pts)))
    for q in (0, len(b.keys) // 2, len(b.keys) - 1):
        a, n = b.starts[q], b.counts[q]
        ix = np.asarray(b.index[a:a + n])
        assert np.all(np.diff(ix) > 0)
        rel = np.asarray(b.xyz[a:a + n], dtype=np.float64)
        assert rel.min() >= 0 and rel.max() < 250.0
        np.testing.assert_allclose(rel + b.corner(q), pts[ix], rtol=0, atol=2e-5)
    T = np.eye(4)
    T[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # turned 90° about z
    T[:3, 3] = [50.0, -20.0, 5.0]
    for centre, cube in (([300.0, 100.0, -40.0], 1500.0), ([-800.0, 900.0, 600.0], 400.0)):
        via_file = read_crop(path, "s", T, centre, cube)
        via_blocks = read_crop(path, "s", T, centre, cube, blocks=b)
        assert via_blocks.via == "blocks" and len(via_blocks.index) > 500
        np.testing.assert_array_equal(np.sort(via_blocks.index), via_file.index)
        o = np.argsort(via_blocks.index)
        np.testing.assert_allclose(via_blocks.registered(T)[o], via_file.registered(T), rtol=0, atol=1e-4)


def test_the_block_cache_is_stale_when_the_cloud_changes_and_a_stopped_build_leaves_nothing(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from cloudet.data.osfiles import list_dir
    from cloudet.data import cloud_identity
    from cloudet.data.block_cache import blocks_dir, build_blocks, load_blocks

    rng = np.random.default_rng(32)
    path = tmp_path / "c.ply"
    write_ply_xyz(path, rng.uniform(-500, 500, (50_000, 3)))
    st = path.stat()
    with monkeypatch.context() as clock:
        # Force the write and the cached digest into the same timestamp window.
        clock.setattr(cloud_identity, "time", SimpleNamespace(time_ns=lambda: st.st_mtime_ns))
        assert build_blocks(tmp_path, "s", path) is not None
    write_ply_xyz(path, rng.uniform(-500, 500, (50_000, 3)))  # the same size, the old mtime
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert load_blocks(tmp_path, "s", path) is None
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3  # during the second pass

    assert build_blocks(tmp_path, "s", path, chunk=10_000, should_stop=stop) is None
    left = sorted(p.name for p in list_dir(blocks_dir(tmp_path, "s")))
    assert not any(n.endswith(".writing") for n in left), left
    assert load_blocks(tmp_path, "s", path) is None  # the old header still names the old cloud
    b = build_blocks(tmp_path, "s", path)
    assert b is not None and load_blocks(tmp_path, "s", path) is not None
    npy = [p.name for p in list_dir(blocks_dir(tmp_path, "s")) if p.name.endswith(".npy")]
    assert len(npy) == 2, npy  # the first build's data files went


def test_the_cache_reuses_a_crop_and_drops_the_oldest(tmp_path, monkeypatch):
    rng = np.random.default_rng(15)
    write_ply_xyz(tmp_path / "c.ply", rng.uniform(-3000, 3000, (200_000, 3)))
    import cloudet.register.face_crops as pd

    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / "c.ply")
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
    import cloudet.register.face_gap as fg
    import cloudet.register.face_crops as pd

    rng = np.random.default_rng(21)
    for sc in scans:
        write_ply_xyz(tmp_path / f"{sc}.ply", rng.uniform(-3000, 3000, (100_000, 3)))
    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    reads = []
    real = pd.read_crop
    monkeypatch.setattr(pd, "read_crop", lambda *a, **k: reads.append(a[1]) or real(*a, **k))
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
    import cloudet.register.face_crops as pd
    from cloudet.register.face_gap import face_gap_project

    rng = np.random.default_rng(22)
    S = _plane(rng, 1_200_000, size=1000.0)  # to ±500 mm: the earlier crop of s (to +380) misses a part
    s = _plane(rng, 600_000, size=1000.0, z=0.4)
    write_ply_xyz(tmp_path / "ref.ply", S)  # (the file system may ignore case: not "S" and "s")
    write_ply_xyz(tmp_path / "other.ply", s)
    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    import cloudet.data.settings as store
    from cloudet.core.pose_uncertainty import PoseCovariance
    from cloudet.data import pose_files

    pose = PoseCovariance(np.eye(12) * 1e-8, np.zeros(3), {"ref": 0, "other": 6},
                               {"ref": np.eye(4), "other": np.eye(4)})
    monkeypatch.setattr(pose_files, "load_pose_covariance", lambda root: pose)
    monkeypatch.setattr(store, "load_settings", lambda root: store.CloudetSettings())
    face, gaps, _info = face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["other"])
    assert list(gaps) == ["ref", "other"] and gaps["ref"].summary["points"] == "pick" and gaps["ref"].summary["n_points"] > 0
    fresh = gaps["other"]
    cache = CropCache()
    cache.get(tmp_path, "other", np.eye(4), [-370.0, 0, 0])  # an earlier pick's crop of s
    again = face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["other"], cache=cache)[1]["other"]
    assert again.summary["n_bins"] == fresh.summary["n_bins"] > 1000


def _pose_ab():
    from cloudet.core.pose_uncertainty import PoseCovariance

    rng = np.random.default_rng(23)
    A = rng.normal(size=(12, 12)) * 1e-4
    return PoseCovariance(A @ A.T, np.zeros(3), {"a": 0, "b": 6}, {"a": np.eye(4), "b": np.eye(4)})


def test_the_tilt_sigma_is_the_full_formula_with_memory_linear_in_the_bins():
    import tracemalloc

    from cloudet.register.face_gap import gap_summary
    from cloudet.core.pose_uncertainty import scan_block

    pose = _pose_ab()
    rng = np.random.default_rng(24)
    i, j = np.meshgrid(np.arange(-15, 15), np.arange(-15, 15))
    i, j = i.ravel(), j.ravel()
    d = 1e-4 * i + 2e-5 * j  # an exact plane: the robust fit keeps every bin
    args = dict(a="a", b="b", pose=pose, face_gap_surface_sigma_mm=0.05, face_gap_block_mm=50.0, n_points_b=1)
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
    for name, M in (("tilt_sigma_urad", Cd), ("tilt_sigma_with_surface_urad", Cd + 2 * 0.05 ** 2 * same)):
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


def test_a_scan_whose_display_points_miss_the_face_is_not_read(tmp_path, monkeypatch):
    """The display points decide which clouds are read: one seeing the face is read and compared,
    one away from it is not read and "does not see this face" (with the count it was judged by)."""
    import cloudet.data.settings as store
    import cloudet.register.face_gap as fg
    import cloudet.register.face_crops as pd
    from cloudet.core.pose_uncertainty import PoseCovariance
    from cloudet.data import pose_files

    rng = np.random.default_rng(33)
    clouds = {"ref": _plane(rng, 300_000), "near": _plane(rng, 200_000, z=0.4), "away": _plane(rng, 200_000, z=40.0)}
    for k, v in clouds.items():
        write_ply_xyz(tmp_path / f"{k}.ply", v)
    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    ids = {"ref": 0, "near": 6, "away": 12}
    pose = PoseCovariance(np.eye(18) * 1e-8, np.zeros(3), ids, {k: np.eye(4) for k in ids})
    monkeypatch.setattr(pose_files, "load_pose_covariance", lambda root: pose)
    monkeypatch.setattr(store, "load_settings", lambda root: store.CloudetSettings())
    reads = []
    real = pd.read_crop
    monkeypatch.setattr(pd, "read_crop", lambda *a, **k: reads.append(a[1]) or real(*a, **k))
    real_slab = pd.read_slab  # another scan's own pick reads only a slab about P
    monkeypatch.setattr(pd, "read_slab", lambda *a, **k: reads.append(a[1]) or real_slab(*a, **k))
    display = {k: v[::100] for k, v in clouds.items()}  # 1 in 100, as decimated display points
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["near", "away"],
                                           display=display)
    assert reads == ["ref", "near"]
    assert info["screen"]["near"] > 1000 and info["screen"]["away"] == 0
    assert gaps["near"].summary["median_um"] == pytest.approx(400.0, abs=5.0)
    assert gaps["away"].summary["n_points"] == 0 and gaps["away"].summary["screened"] == 0
    assert "does not see this face" in dict((r[0], r[1]) for r in legend_rows(face, gaps.values()))["away"]
    rows, unseen = fg.legend_entries(face, list(gaps.values()))
    assert [e.scan for e in rows] == ["ref", "near"] and unseen == ["away"]  # no row for "away"


def test_the_dense_grid_sums_are_the_sorted_ones():
    """The face's local normals and bin medians on a dense grid give exactly what the exact (sorted)
    versions give (a step, a wall and an edge in the points)."""
    from cloudet.register.face_sampling import bin_medians_dense, local_normals_ok_dense
    from cloudet.register.face_gap import local_normals_exact as _local_normals_ok

    rng = np.random.default_rng(34)
    flat = _plane(rng, 200_000, size=400.0)
    flat[flat[:, 0] > 60, 2] += 1.5  # a step
    wall = np.c_[rng.normal(0, 0.01, 30_000), rng.uniform(-200, 200, 30_000), rng.uniform(0, 40, 30_000)]
    pts = np.vstack([flat, wall, rng.uniform(-200, 200, (3_000, 3))]) + [812.3, -455.1, 1290.7]
    n = np.array([0.0, 0.0, 1.0])
    np.testing.assert_array_equal(local_normals_ok_dense(pts, n, 10.0), _local_normals_ok(pts, n, 10.0))
    i, j = np.floor(pts[:, 0] / 5.0).astype(np.int64), np.floor(pts[:, 1] / 5.0).astype(np.int64)
    keys, pos = np.unique(i * 2_000_003 + j, return_inverse=True)
    first = np.unique(pos.ravel(), return_index=True)[1]  # one point of each bin: its (i, j)
    bi, bj = i[first], j[first]
    np.testing.assert_array_equal(bin_medians_dense(pos.ravel(), pts[:, 2], len(keys), 10),
                                  _bin_medians(i, j, pts[:, 2], bi, bj, 10))


def test_the_face_slab_from_the_blocks_gives_the_gap_of_the_whole_crop(tmp_path, monkeypatch):
    """With a block cache another scan's points are read as the face's slab only; its points on the face,
    bins and summary are those of the whole crop."""
    import cloudet.register.face_crops as pd
    from cloudet.data.block_cache import build_blocks

    rng = np.random.default_rng(35)
    S = _plane(rng, 300_000)
    other = np.vstack([_plane(rng, 300_000, size=600.0, z=0.4), rng.uniform(-400, 400, (200_000, 3))])
    T = np.eye(4)
    T[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [120.0, -40.0, 3.0]
    write_ply_xyz(tmp_path / "other.ply", (other - T[:3, 3]) @ T[:3, :3])  # its file frame
    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    face = pick_face(S, np.arange(len(S)), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")
    build_blocks(tmp_path, "other", tmp_path / "other.ply")
    whole = CropCache(use_blocks=False).get_face(tmp_path, "other", T, face)
    slab = CropCache().get_face(tmp_path, "other", T, face)
    assert whole.via == "file" and slab.via == "blocks" and len(slab.index) < len(whole.index) / 2
    a = _pair(face, S, whole.registered(T), "other")[0]  # read whole: its band points, heights and gaps
    b = _pair(face, S, slab.registered(T), "other")[0]
    np.testing.assert_allclose(a.h, b.h, rtol=0, atol=2e-5, equal_nan=True)  # 20 nm: float32 about another centre
    assert len(a.uvh) == len(b.uvh) and a.summary["n_bins"] == b.summary["n_bins"] > 1000
    assert a.summary["median_um"] == pytest.approx(b.summary["median_um"], abs=1e-3)


def test_a_build_sweeps_what_crashed_builds_left_and_stops_while_hashing(tmp_path):
    from cloudet.data.osfiles import list_dir
    from cloudet.data.block_cache import blocks_dir, build_blocks, load_blocks

    rng = np.random.default_rng(36)
    path = tmp_path / "c.ply"
    write_ply_xyz(path, rng.uniform(-500, 500, (20_000, 3)))
    d = blocks_dir(tmp_path, "s")
    d.mkdir(parents=True)
    for junk in ("xyz.0181aa.npy.65868.1.writing", "index.0181aa.npy.65868.1.writing", "blocks.json.9.9.writing",
                 "xyz.78d9bb.npy", "index.78d9bb.npy"):  # a crashed build's temporaries and unnamed data
        (d / junk).write_bytes(b"x" * 100)
    (d / "._xyz.78d9bb.npy").write_bytes(b"x")  # the OS's AppleDouble file: not ours
    assert build_blocks(tmp_path, "s", path, should_stop=lambda: True) is None  # stopped in the hash
    assert not (d / "blocks.json").exists()
    b = build_blocks(tmp_path, "s", path)
    # The build lock remains available to serialize later writers.
    names = sorted(p.name for p in list_dir(d) if p.name != ".building.lock")
    from pathlib import Path

    assert names == sorted(["blocks.json", Path(b.xyz.filename).name, Path(b.index.filename).name]), names
    assert (d / "._xyz.78d9bb.npy").exists()
    # read only: nothing written, not even the hash memo
    memo = d.parent / "cloud_identity.json"
    memo.unlink()
    assert load_blocks(tmp_path, "s", path, write_memo=False) is not None and not memo.exists()


def test_the_face_slab_holds_every_point_of_a_tilted_face_across_block_edges(tmp_path, monkeypatch):
    """A face tilted in the cloud's frame (a general rotation) crossing block edges: the slab's points on
    the face are the whole crop's."""
    import cloudet.register.face_crops as pd
    from cloudet.data.block_cache import build_blocks
    from cloudet.core.se3 import so3_exp

    rng = np.random.default_rng(37)
    R = so3_exp(np.array([0.5, -0.7, 0.3]))
    n = R @ np.array([0.0, 0.0, 1.0])
    base = _plane(rng, 400_000, size=500.0)
    face_pts = base @ R.T + [240.0, 260.0, 255.0]  # near the corner of blocks (250 mm)
    noise = rng.uniform(-100, 600, (300_000, 3))
    T = np.eye(4)
    T[:3, :3] = so3_exp(np.array([-0.2, 0.4, 1.1]))
    T[:3, 3] = [33.0, -71.0, 12.0]
    write_ply_xyz(tmp_path / "o.ply", (np.vstack([face_pts + 0.3 * n, noise]) - T[:3, 3]) @ T[:3, :3])
    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    up = R @ np.array([0.0, 1.0, 0.0])
    face = pick_face(face_pts, np.arange(len(face_pts)), face_pts[0], -n, up, PickParams(), scan="S")
    build_blocks(tmp_path, "o", tmp_path / "o.ply")
    whole = CropCache(use_blocks=False).get_face(tmp_path, "o", T, face)
    slab = CropCache().get_face(tmp_path, "o", T, face)
    a = band_points(face, whole.registered(T), whole.index)[1]
    b = band_points(face, slab.registered(T), slab.index)[1]
    assert len(a) > 100_000
    np.testing.assert_array_equal(np.sort(a), np.sort(b))


def test_p_as_the_common_plane_keeps_the_gaps_between_scans(tmp_path, monkeypatch):
    """P is the mean of the scans' own planes (each its pick, weighted by its bins); the scans' heights
    move with P but their gaps to each other do not: a parallel +400 µm scan stays 400 µm off another,
    a scan tilted 200 µrad tilts P by its share."""
    from cloudet.register.face_gap import datum_words

    rng = np.random.default_rng(51)
    tilt = _plane(rng, 150_000)
    tilt[:, 2] += 2e-4 * tilt[:, 1]
    fg = _project(tmp_path, monkeypatch, {"ref": _plane(rng, 150_000), "par": _plane(rng, 150_000, z=0.4),
                                          "tilt": tilt})
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["par", "tilt"])
    assert set(face.datum) == {"ref", "par", "tilt"} and sum(face.datum_weights) == pytest.approx(1.0)
    assert "common plane of 3 scans" in datum_words(face)
    tilt_of_p = float(np.degrees(np.arccos(abs(face.n @ [0, 0, 1.0])))) * np.pi / 180 * 1e6
    assert tilt_of_p == pytest.approx(200.0 / 3, abs=10.0)  # one scan of three tilted 200 µrad
    assert gaps["par"].summary["pairs"]["ref"]["median_um"] == pytest.approx(400.0, abs=5.0)
    assert gaps["ref"].summary["pairs"]["par"]["median_um"] == pytest.approx(-400.0, abs=5.0)


def test_a_scan_seeing_a_narrow_strip_barely_tilts_the_common_plane(tmp_path, monkeypatch):
    """Each scan's plane weighs as much as the bins its pick covers: a scan seeing a 15 mm strip of the face,
    tilted 2 mrad, tilts P far less than its plane."""
    rng = np.random.default_rng(52)
    strip = _plane(rng, 120_000)
    strip = strip[np.abs(strip[:, 1]) < 7.5]
    strip[:, 2] += 2e-3 * strip[:, 0]
    fg = _project(tmp_path, monkeypatch, {"ref": _plane(rng, 200_000), "strip": strip})
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["strip"])
    w = dict(zip(face.datum, face.datum_weights))
    assert set(w) == {"ref", "strip"} and w["strip"] < 0.08
    assert float(np.arccos(abs(face.n @ [0, 0, 1.0]))) * 1e6 < 0.1 * 2000


def test_the_points_kept_do_not_depend_on_the_frame(scene):
    """Turning everything (the points and the face) keeps the same points: the local-plane test's
    voxels run along the face, not the frame's axes (v2.3 C: the reference frame changes nothing)."""
    from dataclasses import replace

    from cloudet.core.se3 import so3_exp

    _S, _s, face = scene
    pts = _plane(np.random.default_rng(3), 150_000)
    pts[pts[:, 0] > 23.0, 2] += 2.0  # a 2 mm step: which 10 mm voxels straddle it (and fail) depends on the grid
    Q, t = so3_exp([0.5, -0.9, 0.3]), np.array([300.0, -40.0, 1200.0])
    turned = replace(face, seed=Q @ face.seed + t, origin=Q @ face.origin + t, n=Q @ face.n, u=Q @ face.u, v=Q @ face.v)
    a_uvh, a_idx = band_points(face, pts, np.arange(len(pts)))
    b_uvh, b_idx = band_points(turned, pts @ Q.T + t, np.arange(len(pts)))
    np.testing.assert_array_equal(np.sort(a_idx), np.sort(b_idx))


def _bin_medians(i: np.ndarray, j: np.ndarray, h: np.ndarray, bi: np.ndarray, bj: np.ndarray,
                 min_points: int) -> np.ndarray:
    """The medians by sorting the bin keys (written apart from cloudet's dense grid): per bin (bi, bj),
    the median of h over its points (nan with fewer than min_points)."""
    out = np.full(len(bi), np.nan)
    if not len(h):
        return out
    key = i.astype(np.int64) * 2_000_003 + j
    order = np.argsort(key, kind="stable")
    ks, hs = key[order], h[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    ukeys = ks[starts]
    want = bi.astype(np.int64) * 2_000_003 + bj
    pos = np.searchsorted(ukeys, want)
    for q, (p, w) in enumerate(zip(pos, want)):
        if p < len(ukeys) and ukeys[p] == w and ends[p] - starts[p] >= min_points:
            out[q] = float(np.median(hs[starts[p]:ends[p]]))
    return out


# --------------------------------------------------------------------------- the range: every seeing scan's pick (v2.5)


def _project(tmp_path, monkeypatch, clouds: dict):
    """A project of these clouds (registered as they are) for face_gap_project."""
    import cloudet.data.settings as store
    import cloudet.register.face_gap as fg
    from cloudet.core.pose_uncertainty import PoseCovariance
    from cloudet.data import pose_files

    for k, v in clouds.items():
        write_ply_xyz(tmp_path / f"{k}.ply", v)
    from cloudet.register import face_crops

    monkeypatch.setattr(face_crops, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    ids = {k: 6 * i for i, k in enumerate(clouds)}
    pose = PoseCovariance(np.eye(6 * len(ids)) * 1e-8, np.zeros(3), ids, {k: np.eye(4) for k in ids})
    monkeypatch.setattr(pose_files, "load_pose_covariance", lambda root: pose)
    monkeypatch.setattr(store, "load_settings", lambda root: store.CloudetSettings())
    return fg


def _half(rng, n, u_max, z=0.0, noise=0.01):
    p = _plane(rng, n, noise=noise, z=z)
    return p[p[:, 0] <= u_max]


def test_with_two_scans_d_is_the_gap_between_them_as_before(tmp_path, monkeypatch):
    """Two scans on a face: each one's d is its height minus the other's, so it is the gap of before (the
    other scan against the picked one) with the sign of the scan it belongs to; the one-to-one gaps are the
    same numbers. A scan off the face (refused) adds nothing."""
    rng = np.random.default_rng(41)
    S = _half(rng, 200_000, 50.0)
    other = _plane(rng, 200_000, z=0.1)
    other[:, 2] += 1e-4 * other[:, 0]  # and tilted 100 µrad about v
    fg = _project(tmp_path, monkeypatch, {"ref": S, "wide": other, "off": _plane(rng, 100_000, z=5.0)})
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["wide", "off"])
    a, b = gaps["ref"], gaps["wide"]
    both = np.isfinite(a.h) & np.isfinite(b.h)
    np.testing.assert_allclose(b.d[both], (b.h - a.h)[both], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.d[both], -b.d[both], rtol=0, atol=1e-12)
    assert b.summary["median_um"] == pytest.approx(-a.summary["median_um"], abs=1e-6)
    # the gap of before: wide's points above ref's in ref's bins: 100 µm + 100 µrad × u over ref's half (u < 50)
    u = (face.bins_i[both] + 0.5) * face.bin_mm
    assert b.summary["median_um"] == pytest.approx(100.0 + 0.1 * float(np.median(u)), abs=3.0)
    assert b.summary["pairs"]["ref"]["median_um"] == pytest.approx(b.summary["median_um"], abs=1e-6)
    assert b.summary["sigma_um"] == pytest.approx(b.summary["pairs"]["ref"]["sigma_um"], rel=1e-9)
    assert "off" in info["refused"] and "off" not in face.owners


def test_another_scans_pick_widens_the_range(tmp_path, monkeypatch):
    """The picked scan sees the face to u = 50 mm, another all of it (+100 µm): the range is the union of
    both picks; each scan's heights cover its own pick; d is taken in the bins both have."""
    rng = np.random.default_rng(42)
    S = _half(rng, 200_000, 50.0)
    other = _plane(rng, 200_000, z=0.1)
    fg = _project(tmp_path, monkeypatch, {"ref": S, "wide": other})
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["wide"])
    own_s, own_w = face.owners["ref"], face.owners["wide"]
    assert own_w.sum() > 1.4 * own_s.sum() and (own_s | own_w).all()
    g, r = gaps["wide"], gaps["ref"]
    assert np.isfinite(g.h[~own_s]).sum() > 0.9 * (~own_s).sum() and np.isnan(r.h[~own_s]).all()
    assert g.summary["median_um"] == pytest.approx(100.0, abs=5.0) and g.summary["n_bins"] <= own_s.sum()
    assert g.summary["region"]["bins"] == int(own_w.sum()) and info["regions"]["wide"]["points"] == len(g.uvh)
    assert r.summary["region"]["bins"] == int(own_s.sum())


def test_a_scan_off_the_face_or_turned_from_it_is_not_in_the_range(tmp_path, monkeypatch):
    """Another scan whose surface at the pick is 4 mm from P, or whose plane crosses it at 15°, is not
    taken as the face: the range stays S's and the reason is given."""
    rng = np.random.default_rng(43)
    S = _half(rng, 200_000, 50.0)
    far = _plane(rng, 150_000, z=4.0)
    turned = _plane(rng, 150_000)
    turned[:, 2] = np.tan(np.radians(15.0)) * turned[:, 0]  # through the pick, 15° about v
    fg = _project(tmp_path, monkeypatch, {"ref": S, "far": far, "turned": turned})
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["far", "turned"])
    assert list(face.owners) == ["ref"] and face.owners["ref"].all()
    assert "within 3 mm of P" in info["refused"]["far"] and "15.0°" in info["refused"]["turned"]
    assert gaps["turned"].summary["region_note"] == info["refused"]["turned"]
    assert "region" not in gaps["turned"].summary


def test_a_scan_seeing_the_face_only_beside_s_pick_has_no_seed(tmp_path, monkeypatch):
    """The seed is a point of the scan on S's pick (its range, within 3 mm of P): a scan seeing the same
    plane only beside S's pick (u from 80 mm, S to 50 mm) gets none, and its pick is not used."""
    rng = np.random.default_rng(44)
    S = _half(rng, 200_000, 50.0)
    beside = _plane(rng, 150_000)
    beside = beside[beside[:, 0] >= 80.0]
    fg = _project(tmp_path, monkeypatch, {"ref": S, "beside": beside})
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["beside"])
    assert list(face.owners) == ["ref"] and face.owners["ref"].all()
    assert "none of its points lies on the picks of ref" in info["refused"]["beside"]


def test_the_pick_slab_holds_only_points_near_p(tmp_path, monkeypatch):
    """Another scan is read for its pick within ±10 mm of P only, and nothing of it is kept in the cache."""
    rng = np.random.default_rng(45)
    S = _plane(rng, 100_000)
    other = np.vstack([_plane(rng, 100_000, z=0.2), _plane(rng, 100_000, z=30.0)])  # the face, and a plate 30 mm above
    fg = _project(tmp_path, monkeypatch, {"ref": S, "other": other})
    seen = {}
    from cloudet.register import face_crops

    real = face_crops.read_slab
    monkeypatch.setattr(face_crops, "read_slab", lambda *a, **k: seen.setdefault(a[1], real(*a, **k)))
    cache = CropCache()
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["other"], cache=cache)
    slab = seen["other"].registered(np.eye(4))
    assert len(slab) > 90_000 and np.abs(slab[:, 2]).max() <= 10.0  # the plate is not read
    assert "other" in face.owners and all(not k.startswith("other") for k in cache.sizes())


def test_the_zoomed_view_draws_each_scans_pick_or_its_band_points(tmp_path, monkeypatch):
    """The zoomed view and the sections draw a scan's pick (the points its plane was fitted to), and a
    scan without a pick its band points; the legend says which."""
    from cloudet.register.face_gap import legend_entries, shown_points

    rng = np.random.default_rng(46)
    S = _half(rng, 200_000, 50.0)
    fg = _project(tmp_path, monkeypatch, {"ref": S, "wide": _plane(rng, 200_000, z=0.1),
                                          "far": _plane(rng, 40_000, z=0.2)})  # sparse: too few points for its own pick
    face, gaps, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["wide", "far"])
    ref, wide, far = gaps["ref"], gaps["wide"], gaps["far"]
    assert shown_points(face, ref) == (ref.uvh, "pick") or shown_points(face, ref)[1] == "pick"
    assert len(ref.uvh) == face.n_points and shown_points(face, wide)[1] == "pick"
    assert "far" in info["refused"] and shown_points(face, far)[1] == "band" and len(far.uvh) > 0
    rows, _ = legend_entries(face, gaps.values())
    detail = {e.scan: e.detail for e in rows}
    assert "its own pick of the face" in detail["ref"] and "passing the local plane test" in detail["far"]


def test_which_scan_is_picked_changes_nothing(tmp_path, monkeypatch):
    """Picking the same face on another scan's point gives the same range, P and every scan's d (every
    scan alike: the picked scan only seeds the picks)."""
    rng = np.random.default_rng(47)
    clouds = {"a": _plane(rng, 200_000), "b": _plane(rng, 200_000, z=0.2), "c": _half(rng, 150_000, 60.0, z=-0.1)}
    fg = _project(tmp_path, monkeypatch, clouds)
    fa, ga, _ = fg.face_gap_project(tmp_path, "a", [3.0, -2.0, 0.0], DOWN, NORTH, ["b", "c"])
    fb, gb, _ = fg.face_gap_project(tmp_path, "b", [4.0, -1.0, 0.2], DOWN, NORTH, ["a", "c"])
    assert set(fa.owners) == set(fb.owners) == {"a", "b", "c"}
    assert set(zip(fa.bins_i, fa.bins_j)) == set(zip(fb.bins_i, fb.bins_j))
    np.testing.assert_allclose(fa.n, fb.n, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fa.origin, fb.origin, rtol=0, atol=1e-6)
    ka = {(i, j): q for q, (i, j) in enumerate(zip(fa.bins_i, fa.bins_j))}
    order = [ka[(i, j)] for i, j in zip(fb.bins_i, fb.bins_j)]
    for s in "abc":
        np.testing.assert_allclose(ga[s].d[order], gb[s].d, rtol=0, atol=1e-6, equal_nan=True)
        assert ga[s].summary["median_um"] == pytest.approx(gb[s].summary["median_um"], abs=1e-3)


def test_with_one_scan_off_only_its_d_is_large(tmp_path, monkeypatch):
    """Four scans on a face, one of them 300 µm off: its d is +300 µm, the others' stay near 0 (each scan
    against the median of the others), and the spread per bin shows the 300 µm."""
    from cloudet.register.face_gap import spread_per_bin

    rng = np.random.default_rng(48)
    clouds = {"a": _plane(rng, 150_000), "b": _plane(rng, 150_000), "c": _plane(rng, 150_000),
              "d": _plane(rng, 150_000, z=0.3)}
    fg = _project(tmp_path, monkeypatch, clouds)
    face, gaps, _ = fg.face_gap_project(tmp_path, "a", [0, 0, 0], DOWN, NORTH, ["b", "c", "d"])
    assert gaps["d"].summary["median_um"] == pytest.approx(300.0, abs=5.0)
    for s in "abc":
        assert abs(gaps[s].summary["median_um"]) < 5.0, (s, gaps[s].summary["median_um"])
        assert gaps[s].summary["pairs"]["d"]["median_um"] == pytest.approx(-300.0, abs=5.0)
    assert gaps["d"].summary["times_sigma"] > 3.0 > max(gaps[s].summary["times_sigma"] for s in "abc")
    spread = spread_per_bin(gaps.values())
    assert np.nanmedian(spread) * 1e3 == pytest.approx(300.0, abs=10.0)


def _tilted(rng, n, x0, x1, z=0.0, noise=0.01):
    """Points of the plane h = 1e-3 x + 2e-3 y (+ z) over x in [x0, x1], y in ±150 mm."""
    xy = np.c_[rng.uniform(x0, x1, n), rng.uniform(-150, 150, n)]
    return np.c_[xy, z + 1e-3 * xy[:, 0] + 2e-3 * xy[:, 1] + rng.normal(0, noise, n)]


def test_p_is_the_plane_the_scans_lie_on_whatever_part_each_sees(tmp_path, monkeypatch):
    """Scans on one tilted plane, each over another part of it: P is that plane (its normal and its place),
    every scan's own plane lies on it (tilts 0) and the weighted mean of the tilts is 0."""
    rng = np.random.default_rng(61)
    fg = _project(tmp_path, monkeypatch, {"a": _tilted(rng, 150_000, -150, 40), "b": _tilted(rng, 150_000, -40, 150),
                                          "c": _tilted(rng, 80_000, -100, 100)})
    face, gaps, _ = fg.face_gap_project(tmp_path, "a", [0, 0, 0], DOWN, NORTH, ["b", "c"])
    true_n = np.array([-1e-3, -2e-3, 1.0]) / np.linalg.norm([-1e-3, -2e-3, 1.0])
    assert float(np.degrees(np.arccos(abs(face.n @ true_n)))) * np.pi / 180 * 1e6 < 20.0  # within 20 µrad
    assert abs(float((face.origin - [0, 0, 0]) @ true_n)) < 0.005  # on the plane (5 µm)
    for s in "abc":
        assert max(abs(t) for t in face.plane_tilts[s]) < 0.05, (s, face.plane_tilts[s])  # mrad
        assert abs(gaps[s].summary["median_um"]) < 5.0
    w = dict(zip(face.datum, face.datum_weights))
    for k in (0, 1):
        assert abs(sum(w[s] * face.plane_tilts[s][k] for s in w)) < 1e-9


def test_scans_shifted_parallel_leave_p_turned_as_their_plane(tmp_path, monkeypatch):
    """The same tilted plane in every scan, each shifted along it by its own offset: P keeps the planes'
    direction (the offsets move P, not turn it), whatever part each scan sees."""
    rng = np.random.default_rng(62)
    fg = _project(tmp_path, monkeypatch, {"a": _tilted(rng, 150_000, -150, 40, z=0.0),
                                          "b": _tilted(rng, 150_000, -40, 150, z=0.3),
                                          "c": _tilted(rng, 80_000, -100, 100, z=-0.2)})
    face, gaps, _ = fg.face_gap_project(tmp_path, "a", [0, 0, 0], DOWN, NORTH, ["b", "c"])
    true_n = np.array([-1e-3, -2e-3, 1.0]) / np.linalg.norm([-1e-3, -2e-3, 1.0])
    assert float(np.arccos(min(1.0, abs(face.n @ true_n)))) * 1e6 < 20.0
    assert gaps["b"].summary["pairs"]["a"]["median_um"] == pytest.approx(300.0, abs=5.0)
    assert gaps["c"].summary["pairs"]["a"]["median_um"] == pytest.approx(-200.0, abs=5.0)
    from cloudet.register.face_gap import legend_entries

    rows, _ = legend_entries(face, gaps.values())
    assert all("Its own plane against P:" in e.detail and " mrad about u" in e.detail for e in rows)


def _strip(rng, n, u_lo, u_hi, z=0.0, noise=0.01):
    p = _plane(rng, n, size=400.0, noise=noise, z=z)
    return p[(p[:, 0] >= u_lo) & (p[:, 0] <= u_hi) & (np.abs(p[:, 1]) <= 150.0)]


def test_the_range_grows_with_each_scan_so_any_scan_pressed_gives_the_same_face(tmp_path, monkeypatch):
    """v2.7: A and C do not overlap, B overlaps both. Pressed on A, B or C, the face gathers the same scans
    (C joins through B's pick, A through B's), the same range and P, and the same d per scan; a patch at the
    same height beyond the range (100 mm off C's edge) never joins, however many rounds."""
    rng = np.random.default_rng(71)
    clouds = {"A": _strip(rng, 600_000, -150, -20, z=0.0), "B": _strip(rng, 600_000, -60, 60, z=0.05),
              "C": _strip(rng, 600_000, 20, 150, z=0.10),
              "far": _plane(rng, 300_000, size=150.0, z=0.05) + [325.0, 0.0, 0.0]}
    fg = _project(tmp_path, monkeypatch, clouds)
    got = {}
    for pressed, x in (("A", [-100.0, 0, 0]), ("B", [0.0, 0, 0]), ("C", [100.0, 0, 0])):
        others = [k for k in clouds if k != pressed]
        face, gaps, info = fg.face_gap_project(tmp_path, pressed, x, DOWN, NORTH, others)
        got[pressed] = (face, gaps, info)
        assert set(face.owners) == {"A", "B", "C"}, (pressed, info["refused"])
        assert "far" in info["refused"] and "far" not in face.owners
        assert info["rounds"] >= 2 if pressed != "B" else info["rounds"] >= 1
    keys = {k: set(zip((f.origin @ f.u + (f.bins_i + 0.5) * f.bin_mm).round(0),
                       (f.origin @ f.v + (f.bins_j + 0.5) * f.bin_mm).round(0))) for k, (f, _g, _i) in got.items()}
    f0 = got["B"][0]
    for k, (f, gaps, _i) in got.items():
        assert abs(float(f.n @ f0.n)) > 1 - 1e-10 and np.linalg.norm(f.origin - f0.origin) < 0.01, k
        assert len(keys[k] ^ keys["B"]) <= 0.01 * len(keys["B"]), (k, len(keys[k] ^ keys["B"]))
        for sid in "ABC":
            assert gaps[sid].summary["median_um"] == pytest.approx(got["B"][1][sid].summary["median_um"], abs=1.0), (k, sid)
    # the heights as built: over A's bins only B is there (50 µm higher): A's d is −50 µm; C's +50 µm
    assert got["B"][1]["A"].summary["median_um"] == pytest.approx(-50.0, abs=3.0)
    assert got["B"][1]["C"].summary["median_um"] == pytest.approx(50.0, abs=3.0)


def test_a_scan_checked_after_the_pick_joins_as_if_it_had_been_shown_from_the_start(tmp_path, monkeypatch):
    """Review 7: the face reused (face=) with another scan shown: the earlier picks are taken in the pressed
    scan's frame, C joins through B, and the face is the one a fresh pick with all three gives."""
    rng = np.random.default_rng(72)
    clouds = {"A": _strip(rng, 600_000, -150, -20, z=0.0), "B": _strip(rng, 600_000, -60, 60, z=0.05),
              "C": _strip(rng, 600_000, 20, 150, z=0.10)}
    fg = _project(tmp_path, monkeypatch, clouds)
    first, _g, _i = fg.face_gap_project(tmp_path, "A", [-100.0, 0, 0], DOWN, NORTH, ["B"])
    assert set(first.owners) == {"A", "B"}
    again, gaps, info = fg.face_gap_project(tmp_path, "A", [-100.0, 0, 0], DOWN, NORTH, ["B", "C"], face=first)
    fresh, fgaps, _ = fg.face_gap_project(tmp_path, "A", [-100.0, 0, 0], DOWN, NORTH, ["B", "C"])
    assert set(again.owners) == {"A", "B", "C"}
    assert np.linalg.norm(again.origin - fresh.origin) < 1e-6 and abs(float(again.n @ fresh.n)) > 1 - 1e-12
    for sid in "ABC":
        assert gaps[sid].summary["median_um"] == pytest.approx(fgaps[sid].summary["median_um"], abs=1e-6)


def test_a_face_reaching_the_cube_is_read_again_in_a_larger_cube(tmp_path, monkeypatch):
    """D84: a face 2.4 m wide, picked in a 1.5 m cube, reaches its faces; it is read again in a 3 m cube and
    taken whole (no longer beyond); with the cube held at 1.5 m it stays cut."""
    rng = np.random.default_rng(73)
    big = np.c_[rng.uniform(-1200, 1200, (900_000, 2)) * [1, 0.1], rng.normal(0, 0.01, 900_000)]
    fg = _project(tmp_path, monkeypatch, {"ref": big})
    cut, _g, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, [], max_cube_mm=1500.0)
    assert cut.beyond and info["cube_mm"] == 1500.0
    whole, _g, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, [])
    assert not whole.beyond and info["cube_mm"] == 3000.0
    span = lambda f: (f.bins_i.max() - f.bins_i.min() + 1) * f.bin_mm
    assert span(whole) > 2300 > 1600 > span(cut)


def test_a_large_face_reused_is_read_in_the_cube_it_was_taken_in(tmp_path, monkeypatch):
    """Review 5: a 2.4 m face taken in the 3 m cube, a scan checked later is read in that cube too: the same
    face as when both were shown from the start."""
    rng = np.random.default_rng(74)
    strip = lambda n, z: np.c_[rng.uniform(-1200, 1200, (n, 2)) * [1, 0.1], rng.normal(z, 0.01, n)]
    fg = _project(tmp_path, monkeypatch, {"ref": strip(900_000, 0.0), "other": strip(900_000, 0.05)})
    first, _g, info = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, [])
    assert info["cube_mm"] == 3000.0 and first.cube_mm == 3000.0
    later, _g, info2 = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["other"], face=first)
    fresh, _g, _i = fg.face_gap_project(tmp_path, "ref", [0, 0, 0], DOWN, NORTH, ["other"])
    assert info2["cube_mm"] == 3000.0 and len(later.bins_i) == len(fresh.bins_i)
    assert len(later.regions["other"].index) == len(fresh.regions["other"].index)



def test_cylinder_review_explains_insufficient_bin_support(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cloudet.data.scans import Scan, ScanSet, save_scans
    from cloudet.register import face_crops
    from cloudet.register.cylinder_surface import cylinder_review

    point = np.array([5., 0., 0.])
    cylinder = SimpleNamespace(normal=[0., 0., 1.], axis_point=np.zeros(3), radius_mm=5., anchor=point)
    found = SimpleNamespace(faces=[cylinder], labels=np.array([0]), points=point[None, :])
    look = SimpleNamespace(source="source", target="target", found=found)
    save_scans(tmp_path, ScanSet([Scan(scan, f"{scan}.ply") for scan in ("source", "target")]))
    crop = SimpleNamespace(registered=lambda _transform: np.empty((0, 3)))
    monkeypatch.setattr(face_crops, "read_crop", lambda *_args: crop)
    transforms = {scan: np.eye(4) for scan in ("source", "target")}

    with pytest.raises(ValueError, match="No cylinder bins contain enough points"):
        cylinder_review(tmp_path, look, cylinder, transforms)
