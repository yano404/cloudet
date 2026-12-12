from __future__ import annotations

import numpy as np
import pytest
from cloudet.core.plyio import write_ply_xyz
from cloudet.core.picking import PickParams
from cloudet.register.face_crops import CropCache, read_crop
from cloudet.register.face_collection import FaceSeed, RegionOptions
from cloudet.register.face_gap import FaceGapOptions, face_gap_project
from cloudet.register.face_plot import legend_entries, legend_rows
from cloudet.register.face_sampling import band_points, pick_face
from face_gap_testbed import DOWN, NORTH, compare_two_scans, sample_plane, write_placed_clouds, provide_pose_snapshot


@pytest.fixture(scope="module")
def cube_sample(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("cube-sample")
    rng = np.random.default_rng(14)
    pts = rng.uniform(-3000, 3000, (400_000, 3))
    write_ply_xyz(tmp_path / "c.ply", pts)
    T = np.eye(4)
    T[:3, 3] = [100.0, 0.0, 0.0]  # registered = file + 100 mm in x
    c = read_crop(tmp_path / "c.ply", "s", T, [600.0, 0.0, 0.0], 1500.0)
    reg = pts + [100.0, 0.0, 0.0]
    want = np.flatnonzero(np.all(np.abs(reg - [600.0, 0.0, 0.0]) <= 750.0, axis=1))
    return c, T, pts, reg, want


def test_crop_keeps_the_original_vertex_numbers(cube_sample):
    c, _, _, _, want = cube_sample
    np.testing.assert_array_equal(c.index, want)


def test_crop_coordinates_match_the_file_in_both_frames(cube_sample):
    c, T, pts, reg, want = cube_sample
    assert c.points.dtype == np.float32 and c.via == "file"
    np.testing.assert_allclose(c.exported(), pts[want], rtol=0, atol=1e-4)  # float32 about the centre: < 0.1 µm
    np.testing.assert_allclose(c.registered(T), reg[want], rtol=0, atol=1e-4)


def test_crop_reports_which_registered_points_it_contains(cube_sample):
    c, *_ = cube_sample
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
        np.testing.assert_array_equal(b.xyz[a:a + n], pts[ix])
        rel = b.xyz[a:a + n] - b.corner(q)
        assert rel.min() >= 0 and rel.max() < 250.0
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


@pytest.fixture
def changed_cached_cloud(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from cloudet.data import cloud_identity
    from cloudet.data.block_cache import build_blocks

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
    return path


def test_cache_detects_changed_points_with_the_old_mtime(tmp_path, changed_cached_cloud):
    from cloudet.data.block_cache import load_blocks

    path = changed_cached_cloud
    assert load_blocks(tmp_path, "s", path) is None


@pytest.fixture
def stopped_block_rebuild(tmp_path, changed_cached_cloud):
    from cloudet.data.block_cache import build_blocks

    path = changed_cached_cloud
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3  # during the second pass

    assert build_blocks(tmp_path, "s", path, chunk=10_000, should_stop=stop) is None
    return path


def test_cancelled_block_build_leaves_no_staging_files(tmp_path, stopped_block_rebuild):
    from cloudet.data.osfiles import list_dir
    from cloudet.data.block_cache import blocks_dir, load_blocks

    path = stopped_block_rebuild
    left = sorted(p.name for p in list_dir(blocks_dir(tmp_path, "s")))
    assert not any(n.endswith(".writing") for n in left), left
    assert load_blocks(tmp_path, "s", path) is None  # the old header still names the old cloud


def test_rebuilding_the_cache_removes_earlier_block_data(tmp_path, stopped_block_rebuild):
    from cloudet.data.osfiles import list_dir
    from cloudet.data.block_cache import blocks_dir, build_blocks, load_blocks

    path = stopped_block_rebuild
    b = build_blocks(tmp_path, "s", path)
    assert b is not None and load_blocks(tmp_path, "s", path) is not None
    npy = [p.name for p in list_dir(blocks_dir(tmp_path, "s")) if p.name.endswith(".npy")]
    assert len(npy) == 2, npy  # the first build's data files went


@pytest.fixture(scope="module")
def crop_cloud(tmp_path_factory):
    file = tmp_path_factory.mktemp("crop-source") / "c.ply"
    rng = np.random.default_rng(15)
    write_ply_xyz(file, rng.uniform(-3000, 3000, (200_000, 3)))
    return file


@pytest.fixture
def crop_cache_with_an_entry(tmp_path, monkeypatch, crop_cloud):
    import cloudet.register.face_crops as pd

    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: crop_cloud)
    cache = CropCache(max_points=5_000)
    a = cache.get(tmp_path, "s", np.eye(4), [0, 0, 0])
    return cache, a


def test_nearby_request_reuses_the_same_crop(tmp_path, crop_cache_with_an_entry):
    cache, a = crop_cache_with_an_entry
    assert cache.get(tmp_path, "s", np.eye(4), [100, 0, 0]) is a


def test_cache_evicts_an_unused_crop_at_its_limit(tmp_path, crop_cache_with_an_entry):
    cache, a = crop_cache_with_an_entry
    assert cache.get(tmp_path, "s", np.eye(4), [100, 0, 0]) is a
    cache.begin()  # a new computation: the first crop is no longer in use
    b = cache.get(tmp_path, "s", np.eye(4), [2000, 0, 0])
    assert b is not a and cache.points() == len(b.points)  # the first went: over the cap


def _counting_cache(tmp_path, monkeypatch, scans, max_points):
    """A cache over identical PLY files (one per scan) that counts the reads."""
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


@pytest.fixture
def cache_with_face_box(tmp_path, monkeypatch):
    cache, reads = _counting_cache(tmp_path, monkeypatch, ["s"], max_points=10_000_000)
    T = np.eye(4)
    left = cache.get(tmp_path, "s", T, [-370.0, 0, 0])  # left by an earlier pick
    face_box = (np.array([-705.0, -50, -3]), np.array([700.0, 50, 3]))
    return cache, reads, T, left, face_box


def test_cache_expands_the_crop_to_hold_the_whole_face(tmp_path, cache_with_face_box):
    cache, reads, T, left, face_box = cache_with_face_box
    c = cache.get(tmp_path, "s", T, need=face_box)
    assert c is not left and c.covers(*face_box) and len(reads) == 2  # the old one does not hold the face
    assert cache.get(tmp_path, "s", T, need=face_box) is c and len(reads) == 2


def test_alignment_change_requires_a_different_crop(tmp_path, cache_with_face_box):
    cache, reads, T, _, face_box = cache_with_face_box
    c = cache.get(tmp_path, "s", T, need=face_box)
    T2 = T.copy()
    T2[0, 3] = 0.5  # a new adjustment
    assert cache.get(tmp_path, "s", T2, need=face_box) is not c and len(reads) == 3


def test_another_scan_sees_the_whole_face_whatever_was_read_before(tmp_path, monkeypatch):
    """The gap of s is the same with a fresh crop and after an earlier pick left s's crop off-centre."""
    import cloudet.register.face_crops as pd

    rng = np.random.default_rng(22)
    S = sample_plane(rng, 1_200_000, size=1000.0)  # to ±500 mm: the earlier crop of s (to +380) misses a part
    s = sample_plane(rng, 600_000, size=1000.0, z=0.4)
    write_ply_xyz(tmp_path / "ref.ply", S)  # (the file system may ignore case: not "S" and "s")
    write_ply_xyz(tmp_path / "other.ply", s)
    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    from cloudet.core.pose_uncertainty import PoseCovariance

    pose = PoseCovariance(np.eye(12) * 1e-8, np.zeros(3), {"ref": 0, "other": 6},
                               {"ref": np.eye(4), "other": np.eye(4)})
    provide_pose_snapshot(monkeypatch, pose)
    face, gaps, _info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["other"])
    assert list(gaps) == ["ref", "other"] and gaps["ref"].summary["points"] == "pick" and gaps["ref"].summary["n_points"] > 0
    fresh = gaps["other"]
    cache = CropCache()
    cache.get(tmp_path, "other", np.eye(4), [-370.0, 0, 0])  # an earlier pick's crop of s
    again = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["other"], cache=cache)[1]["other"]
    assert again.summary["n_bins"] == fresh.summary["n_bins"] > 1000


def test_a_scan_whose_display_points_miss_the_face_is_not_read(tmp_path, monkeypatch):
    """The display points decide which clouds are read: one seeing the face is read and compared,
    one away from it is not read and "does not see this face" (with the count it was judged by)."""
    import cloudet.register.face_crops as pd
    from cloudet.core.pose_uncertainty import PoseCovariance

    rng = np.random.default_rng(33)
    clouds = {"ref": sample_plane(rng, 300_000), "near": sample_plane(rng, 200_000, z=0.4), "away": sample_plane(rng, 200_000, z=40.0)}
    for k, v in clouds.items():
        write_ply_xyz(tmp_path / f"{k}.ply", v)
    monkeypatch.setattr(pd, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    ids = {"ref": 0, "near": 6, "away": 12}
    pose = PoseCovariance(np.eye(18) * 1e-8, np.zeros(3), ids, {k: np.eye(4) for k in ids})
    provide_pose_snapshot(monkeypatch, pose)
    reads = []
    real = pd.read_crop
    monkeypatch.setattr(pd, "read_crop", lambda *a, **k: reads.append(a[1]) or real(*a, **k))
    real_slab = pd.read_slab  # another scan's own pick reads only a slab about P
    monkeypatch.setattr(pd, "read_slab", lambda *a, **k: reads.append(a[1]) or real_slab(*a, **k))
    display = {k: v[::100] for k, v in clouds.items()}  # 1 in 100, as decimated display points
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["near", "away"],
                                        options=FaceGapOptions(regions=RegionOptions(display=display)))
    assert reads == ["ref", "near"]
    assert info["screen"]["near"] > 1000 and info["screen"]["away"] == 0
    assert gaps["near"].summary["median_um"] == pytest.approx(400.0, abs=5.0)
    assert gaps["away"].summary["n_points"] == 0 and gaps["away"].summary["screened"] == 0
    assert "does not see this face" in dict((r[0], r[1]) for r in legend_rows(face, gaps.values()))["away"]
    rows, unseen = legend_entries(face, list(gaps.values()))
    assert [entry.key for entry in rows] == ["ref", "near"] and unseen == ["away"]


def test_the_face_slab_from_the_blocks_gives_the_gap_of_the_whole_crop(tmp_path, monkeypatch):
    """With a block cache another scan's points are read as the face's slab only; its points on the face,
    bins and summary are those of the whole crop."""
    import cloudet.register.face_crops as pd
    from cloudet.data.block_cache import build_blocks

    rng = np.random.default_rng(35)
    S = sample_plane(rng, 300_000)
    other = np.vstack([sample_plane(rng, 300_000, size=600.0, z=0.4), rng.uniform(-400, 400, (200_000, 3))])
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
    a = compare_two_scans(face, S, whole.registered(T), "other")[0]  # read whole: its band points, heights and gaps
    b = compare_two_scans(face, S, slab.registered(T), "other")[0]
    np.testing.assert_allclose(a.h, b.h, rtol=0, atol=2e-5, equal_nan=True)  # 20 nm: float32 about another centre
    assert len(a.uvh) == len(b.uvh) and a.summary["n_bins"] == b.summary["n_bins"] > 1000
    assert a.summary["median_um"] == pytest.approx(b.summary["median_um"], abs=1e-3)


@pytest.fixture
def cloud_with_abandoned_blocks(tmp_path):
    from cloudet.data.block_cache import blocks_dir
    rng = np.random.default_rng(36)
    path = tmp_path / "c.ply"
    write_ply_xyz(path, rng.uniform(-500, 500, (20_000, 3)))
    d = blocks_dir(tmp_path, "s")
    d.mkdir(parents=True)
    for junk in ("xyz.0181aa.npy.65868.1.writing", "index.0181aa.npy.65868.1.writing", "blocks.json.9.9.writing",
                 "xyz.78d9bb.npy", "index.78d9bb.npy"):  # a crashed build's temporaries and unnamed data
        (d / junk).write_bytes(b"x" * 100)
    (d / "._xyz.78d9bb.npy").write_bytes(b"x")  # the OS's AppleDouble file: not ours
    return path, d


def test_cancelling_during_hashing_leaves_no_index(tmp_path, cloud_with_abandoned_blocks):
    from cloudet.data.block_cache import build_blocks

    path, d = cloud_with_abandoned_blocks
    assert build_blocks(tmp_path, "s", path, should_stop=lambda: True) is None  # stopped in the hash
    assert not (d / "blocks.json").exists()


@pytest.fixture
def rebuilt_blocks(tmp_path, cloud_with_abandoned_blocks):
    from cloudet.data.block_cache import build_blocks

    path, directory = cloud_with_abandoned_blocks
    build_blocks(tmp_path, "s", path, should_stop=lambda: True)
    blocks = build_blocks(tmp_path, "s", path)
    return path, directory, blocks


def test_block_rebuild_removes_abandoned_cache_files(rebuilt_blocks):
    from pathlib import Path
    from cloudet.data.osfiles import list_dir

    _, d, b = rebuilt_blocks
    # The build lock remains available to serialize later writers.
    names = sorted(p.name for p in list_dir(d) if p.name != ".building.lock")
    assert names == sorted(["blocks.json", Path(b.xyz.filename).name, Path(b.index.filename).name]), names
    assert (d / "._xyz.78d9bb.npy").exists()


def test_reading_blocks_can_leave_the_digest_memo_unwritten(tmp_path, rebuilt_blocks):
    from cloudet.data.block_cache import load_blocks

    path, d, _ = rebuilt_blocks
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
    base = sample_plane(rng, 400_000, size=500.0)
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


def test_the_pick_slab_holds_only_points_near_p(tmp_path, monkeypatch):
    """Another scan is read for its pick within ±10 mm of P only, and nothing of it is kept in the cache."""
    rng = np.random.default_rng(45)
    S = sample_plane(rng, 100_000)
    other = np.vstack([sample_plane(rng, 100_000, z=0.2), sample_plane(rng, 100_000, z=30.0)])  # the face, and a plate 30 mm above
    write_placed_clouds(tmp_path, monkeypatch, {"ref": S, "other": other})
    seen = {}
    from cloudet.register import face_crops

    real = face_crops.read_slab
    monkeypatch.setattr(face_crops, "read_slab", lambda *a, **k: seen.setdefault(a[1], real(*a, **k)))
    cache = CropCache()
    face, gaps, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["other"], cache=cache)
    slab = seen["other"].registered(np.eye(4))
    assert len(slab) > 90_000 and np.abs(slab[:, 2]).max() <= 10.0  # the plate is not read
    assert "other" in face.owners and all(not k.startswith("other") for k in cache.sizes())


def test_a_face_reaching_the_cube_is_read_again_in_a_larger_cube(tmp_path, monkeypatch):
    """D84: a face 2.4 m wide, picked in a 1.5 m cube, reaches its faces; it is read again in a 3 m cube and
    taken whole (no longer beyond); with the cube held at 1.5 m it stays cut."""
    rng = np.random.default_rng(73)
    big = np.c_[rng.uniform(-1200, 1200, (900_000, 2)) * [1, 0.1], rng.normal(0, 0.01, 900_000)]
    write_placed_clouds(tmp_path, monkeypatch, {"ref": big})
    cut, _g, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), [], options=FaceGapOptions(max_cube_mm=1500.0))
    assert cut.beyond and info["cube_mm"] == 1500.0
    whole, _g, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), [])
    assert not whole.beyond and info["cube_mm"] == 3000.0
    span = lambda f: (f.bins_i.max() - f.bins_i.min() + 1) * f.bin_mm
    assert span(whole) > 2300 > 1600 > span(cut)


def test_a_large_face_reused_is_read_in_the_cube_it_was_taken_in(tmp_path, monkeypatch):
    """Review 5: a 2.4 m face taken in the 3 m cube, a scan checked later is read in that cube too: the same
    face as when both were shown from the start."""
    rng = np.random.default_rng(74)
    strip = lambda n, z: np.c_[rng.uniform(-1200, 1200, (n, 2)) * [1, 0.1], rng.normal(z, 0.01, n)]
    write_placed_clouds(tmp_path, monkeypatch, {"ref": strip(900_000, 0.0), "other": strip(900_000, 0.05)})
    first, _g, info = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), [])
    assert info["cube_mm"] == 3000.0 and first.cube_mm == 3000.0
    later, _g, info2 = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["other"], previous=first)
    fresh, _g, _i = face_gap_project(tmp_path, FaceSeed("ref", [0, 0, 0], DOWN, NORTH), ["other"])
    assert info2["cube_mm"] == 3000.0 and len(later.bins_i) == len(fresh.bins_i)
    assert len(later.regions["other"].index) == len(fresh.regions["other"].index)
