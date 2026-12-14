"""Disk cache for VoxelHashGrid (fingerprint hit / miss)."""

import os
from pathlib import Path

import numpy as np
import pytest

from cloudet.data import cloud_identity as hashing

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.cloud_identity import capture_cloud_source
from cloudet.data.files import track_publications
from cloudet.data.layout import scan_dir
from cloudet.data.scan_projects import build_scan_caches
from cloudet.data.scans import Scan
from cloudet.data.settings import load_settings
from cloudet.data.spatial_cache import (
    display_cache_path,
    grid_cache_path,
    load_display_xyz,
    load_voxel_grid,
    save_display_xyz,
    save_voxel_grid,
    source_fingerprint,
    voxel_grid_cache_fresh,
)
from cloudet.core.neighbors import VoxelHashGrid, display_xyz
from tests.support.project_records import read_project_json


def _write_cloud(tmp_path: Path, pts: np.ndarray) -> Path:
    path = tmp_path / "cloud.ply"
    write_ply_xyz(path, pts)
    return path


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.uniform(-20, 20, size=(3_000, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    grid = VoxelHashGrid(pts, cell_size=10.0)
    saved = save_voxel_grid(project, grid, ply)
    assert saved is not None
    assert saved == grid_cache_path(project, 10.0)

    loaded = load_voxel_grid(project, pts, ply, 10.0)
    assert loaded is not None
    center = np.array([0.0, 0.0, 0.0])
    assert np.array_equal(
        np.sort(loaded.radius_indices(center, 7.0)),
        np.sort(grid.radius_indices(center, 7.0)),
    )


def test_fingerprint_n_points_mismatch(tmp_path):
    rng = np.random.default_rng(1)
    pts = rng.uniform(-10, 10, size=(1_000, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(pts, cell_size=5.0), ply)
    other = pts[:-10]
    assert load_voxel_grid(project, other, ply, 5.0) is None


def test_fingerprint_cell_size_mismatch(tmp_path):
    rng = np.random.default_rng(2)
    pts = rng.uniform(-10, 10, size=(800, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(pts, cell_size=10.0), ply)
    assert load_voxel_grid(project, pts, ply, 4.0) is None
    assert load_voxel_grid(project, pts, ply, 10.0) is not None


def test_same_size_edit_invalidates_cache(tmp_path):
    """A cloud rewritten with the same size makes the cache stale."""
    rng = np.random.default_rng(3)
    pts = rng.uniform(-10, 10, size=(500, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(pts, cell_size=8.0), ply)
    st = ply.stat()
    write_ply_xyz(ply, pts[::-1].copy())  # same size, other content
    os.utime(ply, ns=(st.st_atime_ns, st.st_mtime_ns))  # within the file system's time resolution: same mtime
    assert ply.stat().st_mtime_ns == st.st_mtime_ns and ply.stat().st_size == st.st_size
    assert load_voxel_grid(project, pts, ply, 8.0) is None


@pytest.fixture
def replaced_cloud(relocated_cloud):
    cache, path, points, _ = relocated_cloud
    original = capture_cloud_source(path)
    stat = path.stat()
    changed = points + [500, 0, 0]
    write_ply_xyz(path, changed)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    return cache, path, original, points, changed


def test_stale_points_cannot_publish_grid(replaced_cloud):
    cache, path, original, points, changed = replaced_cloud
    grid = VoxelHashGrid(points, cell_size=8.0)
    assert save_voxel_grid(cache, grid, original) is None
    assert load_voxel_grid(cache, changed, path, 8.0) is None


def test_stale_points_cannot_publish_display(replaced_cloud):
    cache, path, original, points, changed = replaced_cloud
    displayed = display_xyz(points, 1.0, 500, backend="numpy")
    assert save_display_xyz(
        cache, displayed, original, len(points), voxel_size=1.0, max_points=500, backend="numpy",
    ) is None
    assert load_display_xyz(cache, len(changed), path, voxel_size=1.0, max_points=500, backend="numpy") is None


@pytest.fixture
def relocated_cloud(tmp_path):
    import shutil

    points = np.random.default_rng(7).uniform(-10, 10, size=(2_000, 3))
    original = tmp_path / "a"
    original.mkdir()
    cloud = _write_cloud(original, points)
    save_voxel_grid(original / "proj", VoxelHashGrid(points, cell_size=8.0), cloud)
    display = display_xyz(points, 1.0, 500, backend="numpy")
    save_display_xyz(original / "proj", display, cloud, len(points), voxel_size=1.0, max_points=500, backend="numpy")
    relocated = tmp_path / "b"
    shutil.copytree(original, relocated)
    stat = (relocated / "cloud.ply").stat()
    os.utime(relocated / "cloud.ply", ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    shutil.rmtree(original)
    return relocated / "proj", relocated / "cloud.ply", points, display


def test_relocated_cloud_keeps_grid_cache(relocated_cloud):
    project, cloud, points, _ = relocated_cloud
    assert voxel_grid_cache_fresh(project, cloud, len(points), 8.0)
    assert load_voxel_grid(project, points, cloud, 8.0) is not None


def test_relocated_cloud_keeps_display_cache(relocated_cloud):
    project, cloud, points, expected = relocated_cloud
    actual = load_display_xyz(project, len(points), cloud, voxel_size=1.0, max_points=500, backend="numpy")
    assert actual is not None and np.array_equal(actual, expected)


def test_absolute_cache_matches_in_place(tmp_path):
    """Caches written before the identity was by content are not rebuilt while the cloud has not moved.

    A cache recorded with the absolute path still matches the cloud in place.
    """
    import json

    rng = np.random.default_rng(8)
    pts = rng.uniform(-10, 10, size=(600, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(pts, cell_size=8.0), ply)
    meta = grid_cache_path(project, 8.0) / "meta.json"
    doc = read_project_json(meta)
    doc.pop("content_sha1")
    token = doc.pop("generation")
    for attachment in meta.parent.glob(f"*.{token}.npy"):
        attachment.rename(attachment.with_name(attachment.name.replace(f".{token}", "")))
    st = ply.stat()
    doc |= {"source_path": str(ply.resolve()), "mtime_ns": st.st_mtime_ns}  # how it used to be written
    meta.write_text(json.dumps(doc))
    assert load_voxel_grid(project, pts, ply, 8.0) is not None
    os.utime(ply, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # touched since: not trusted
    assert load_voxel_grid(project, pts, ply, 8.0) is None


def test_corrupt_cache_returns_none(tmp_path):
    rng = np.random.default_rng(5)
    pts = rng.uniform(-5, 5, size=(200, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    path = grid_cache_path(project, 10.0)
    path.mkdir(parents=True)
    (path / "meta.json").write_text("{not json", encoding="utf-8")
    assert load_voxel_grid(project, pts, ply, 10.0) is None


def test_missing_cache_returns_none(tmp_path):
    rng = np.random.default_rng(4)
    pts = rng.uniform(-5, 5, size=(100, 3))
    ply = _write_cloud(tmp_path, pts)
    assert load_voxel_grid(tmp_path / "proj", pts, ply, 10.0) is None


def test_preparation_rebuilds_missing_array(relocated_cloud):
    project, cloud, points, _ = relocated_cloud
    scan = Scan("sample", str(cloud))
    cell = VoxelHashGrid.cell_size_for_radius(load_settings(project).detection.local_radius_mm)
    directory = scan_dir(project, scan.id)
    build_scan_caches(project, scan)
    order, = grid_cache_path(directory, cell).glob("order.*.npy")
    order.unlink()

    assert not voxel_grid_cache_fresh(directory, cloud, len(points), cell)
    assert load_voxel_grid(directory, points, cloud, cell) is None
    assert build_scan_caches(project, scan)["grid"] == "built"
    assert load_voxel_grid(directory, points, cloud, cell) is not None


def test_interrupted_save_keeps_loaded_grid(relocated_cloud):
    project, cloud, points, _ = relocated_cloud
    grid = VoxelHashGrid(points, cell_size=8.0)
    directory = grid_cache_path(project, grid.cell_size)
    previous = {path: path.read_bytes() for path in directory.iterdir()}

    def interrupt(_source, target):
        if target.name.startswith("order."):
            raise OSError("interrupted before writing the grid")

    with track_publications(interrupt):
        assert save_voxel_grid(project, grid, cloud) is None

    assert {path: path.read_bytes() for path in directory.iterdir()} == previous
    assert load_voxel_grid(project, points, cloud, grid.cell_size) is not None


def test_source_fingerprint_tracks_file(tmp_path):
    from cloudet.data.cloud_identity import cloud_identity

    pts = np.zeros((10, 3))
    ply = _write_cloud(tmp_path, pts)
    fp = source_fingerprint(ply, 10, 10.0)
    assert fp["n_points"] == 10
    assert fp["cell_size"] == 10.0
    assert fp["size_bytes"] == ply.stat().st_size
    assert fp["content_sha1"] == cloud_identity(ply)["content_sha1"]
    assert "source_path" not in fp and "mtime_ns" not in fp


def test_display_xyz_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(6)
    pts = rng.uniform(-30, 30, size=(5_000, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    kwargs = dict(voxel_size=2.0, max_points=800, backend="numpy")
    xyz = display_xyz(pts, **kwargs)
    saved = save_display_xyz(project, xyz, ply, len(pts), **kwargs)
    assert saved is not None
    assert saved == display_cache_path(project, **kwargs)
    loaded = load_display_xyz(project, len(pts), ply, **kwargs)
    assert loaded is not None
    assert np.array_equal(loaded, xyz)


def test_display_xyz_settings_mismatch(tmp_path):
    rng = np.random.default_rng(7)
    pts = rng.uniform(-10, 10, size=(1_200, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    xyz = display_xyz(pts, voxel_size=1.0, max_points=400, backend="numpy")
    save_display_xyz(
        project, xyz, ply, len(pts), voxel_size=1.0, max_points=400, backend="numpy"
    )
    assert load_display_xyz(
        project, len(pts), ply, voxel_size=2.0, max_points=400, backend="numpy"
    ) is None
    assert load_display_xyz(
        project, len(pts), ply, voxel_size=1.0, max_points=200, backend="numpy"
    ) is None
    assert load_display_xyz(
        project, len(pts) - 10, ply, voxel_size=1.0, max_points=400, backend="numpy"
    ) is None
    assert load_display_xyz(
        project, len(pts), ply, voxel_size=1.0, max_points=400, backend="numpy"
    ) is not None
    assert load_display_xyz(
        project, len(pts), ply, voxel_size=1.0, max_points=400, backend="open3d"
    ) is None


def test_read_keeps_unknown_archive(tmp_path):
    """Reading leaves an unrecognized archive in place."""
    rng = np.random.default_rng(8)
    pts = rng.uniform(-5, 5, size=(100, 3))
    ply = _write_cloud(tmp_path, pts)
    project = tmp_path / "proj"
    cache = project / "cache"
    cache.mkdir(parents=True)
    bomb = cache / "voxel_grid_c10.npz"
    bomb.write_bytes(b"PK" + b"\x00" * 100)
    assert load_voxel_grid(project, pts, ply, 10.0) is None
    assert bomb.exists()



def test_any_cloud_change_updates_identity(tmp_path):
    """Not a sample: a cloud of several MiB with points moved in its middle is another cloud.

    A change anywhere in a large cloud changes its identity.
    """
    from cloudet.core.plyio import read_ply_xyz
    from cloudet.data.cloud_identity import cloud_identity

    rng = np.random.default_rng(9)
    pts = rng.uniform(-100, 100, size=(400_000, 3))  # 9.6 MB
    ply = _write_cloud(tmp_path, pts)
    before = cloud_identity(ply)
    moved = read_ply_xyz(ply)
    moved[150_000:160_000] += 5.0
    write_ply_xyz(ply, moved)
    assert ply.stat().st_size == before["size_bytes"]
    assert cloud_identity(ply) != before


@pytest.fixture
def cloud_identity_reads(tmp_path, monkeypatch):
    from cloudet.data import cloud_identity

    points = np.random.default_rng(10).uniform(-10, 10, size=(5_000, 3))
    cloud = _write_cloud(tmp_path, points)
    past = cloud.stat().st_mtime_ns - 10 * 10**9
    os.utime(cloud, ns=(past, past))
    stable_time = cloud.stat().st_ctime_ns + 2 * cloud_identity.RACY_NS
    monkeypatch.setattr(cloud_identity.time, "time_ns", lambda: stable_time)
    memo = tmp_path / "proj" / "cache"
    reads = []
    digest = cloud_identity.file_digest

    def count_reads(path, **kwargs):
        reads.append(path)
        return digest(path, **kwargs)

    monkeypatch.setattr(cloud_identity, "file_digest", count_reads)
    return cloud, memo, reads, cloud_identity.cloud_identity


def test_unchanged_file_reuses_identity(cloud_identity_reads):
    """Unchanged file reuses cached identity."""
    cloud, memo, reads, identity = cloud_identity_reads
    first = identity(cloud, memo_dir=memo)
    assert identity(cloud, memo_dir=memo) == first
    assert len(reads) == 1


def test_cancellable_reads_reuse_digest(cloud_identity_reads):
    cloud, _memo, reads, identity = cloud_identity_reads
    first = identity(cloud, write_memo=False, should_stop=lambda: False)
    assert identity(cloud, write_memo=False, should_stop=lambda: False) == first
    assert len(reads) == 1


def test_cancellation_refuses_cached_digest(cloud_identity_reads):
    cloud, _memo, reads, identity = cloud_identity_reads
    identity(cloud, write_memo=False, should_stop=lambda: False)

    with pytest.raises(InterruptedError, match="stopped"):
        identity(cloud, write_memo=False, should_stop=lambda: True)

    assert len(reads) == 1


def test_changed_source_is_not_memoized(cloud_identity_reads, monkeypatch):
    cloud, _memo, _reads, identity = cloud_identity_reads

    digest = hashing.file_digest

    def replace_source(path, **options):
        checked = digest(path, **options)
        path.write_bytes(b"changed during hashing")
        return checked

    monkeypatch.setattr(hashing, "file_digest", replace_source)

    original = identity(cloud, write_memo=False)
    monkeypatch.setattr(hashing, "file_digest", digest)

    assert identity(cloud, write_memo=False) != original


def test_moved_file_rehashes_same_identity(cloud_identity_reads):
    """Moved file is hashed again for same identity."""
    import shutil

    cloud, memo, reads, identity = cloud_identity_reads
    first = identity(cloud, memo_dir=memo)
    moved = cloud.with_name("moved.ply")
    shutil.copy(cloud, moved)
    assert identity(moved, memo_dir=memo) == first
    assert len(reads) == 2



def test_coarse_mtime_forces_new_hash(tmp_path):
    """racy-git: a cloud hashed within RACY_NS of its mtime may be rewritten with the same size and
    mtime; its record is not trusted until it is older than that, so the rewrite is seen.

    A record made within the time resolution of the files mtime is not trusted.
    """
    import cloudet.data.cloud_identity as ci

    pts = np.random.default_rng(12).uniform(-10, 10, size=(3_000, 3))
    ply = _write_cloud(tmp_path, pts)
    memo = tmp_path / "proj" / "cache"
    first = ci.cloud_identity(ply, memo_dir=memo)  # just written: a racy record
    st = ply.stat()
    write_ply_xyz(ply, pts[::-1].copy())
    os.utime(ply, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert ci.cloud_identity(ply, memo_dir=memo) != first


def test_cancel_after_thinning_blocks_cache(tmp_path, monkeypatch):
    """Cancelling after display decimation does not publish cache."""
    from cloudet.data import display_points

    points = np.random.default_rng(7).uniform(-10., 10., (2_000, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "project"
    stopped = False
    decimate = display_points.display_xyz

    def stop_after_decimation(*args, **kwargs):
        nonlocal stopped
        result = decimate(*args, **kwargs)
        stopped = True
        return result

    monkeypatch.setattr(display_points, "display_xyz", stop_after_decimation)
    result = display_points.prepare_display_points(
        project, cloud, len(points), lambda: points, (1., 500, "numpy"), should_stop=lambda: stopped,
    )

    assert len(result.points) > 0
    assert not project.exists()


def test_cancel_during_hash_blocks_cache(tmp_path, monkeypatch):
    """Cancelling during index fingerprint does not publish cache."""
    from cloudet.data import cloud_identity

    points = np.random.default_rng(7).uniform(-10., 10., (2_000, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "project"
    stopped = False
    digest = cloud_identity.file_digest

    def stop_during_digest(path, **options):
        nonlocal stopped
        stopped = True
        return digest(path, **options)

    monkeypatch.setattr(cloud_identity, "file_digest", stop_during_digest)
    result = save_voxel_grid(project, VoxelHashGrid(points, cell_size=8.0), cloud, should_stop=lambda: stopped)

    assert result is None
    assert not project.exists()
