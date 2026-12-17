"""Disk cache for VoxelHashGrid (fingerprint hit / miss)."""

from dataclasses import replace
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from cloudet.core.neighbors import VoxelHashGrid, display_xyz
from cloudet.core.plyio import write_ply_xyz, read_ply_xyz
from cloudet.data import cloud_identity as hashing
from cloudet.data import display_points
from cloudet.data.cloud_identity import capture_cloud_source, cloud_identity
from cloudet.data.files import track_publications
from cloudet.data.formats import cache_document, load_cache
from cloudet.data.layout import scan_dir
from cloudet.data.scan_projects import build_scan_caches
from cloudet.data.scans import Scan
from cloudet.data.settings import ViewSettings, load_settings
from cloudet.data.spatial_cache import (
    CACHE_VERSION,
    display_cache_path,
    display_key,
    grid_cache_path,
    load_display_xyz,
    load_voxel_grid,
    save_display_xyz,
    save_voxel_grid,
    source_fingerprint,
    voxel_grid_cache_fresh,
)
from tests.support.project_records import read_project_json


def _write_cloud(tmp_path: Path, points: np.ndarray) -> Path:
    path = tmp_path / "cloud.ply"
    write_ply_xyz(path, points)
    return path


def test_save_load_roundtrip(tmp_path):
    random = np.random.default_rng(0)
    points = random.uniform(-20, 20, size=(3_000, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    grid = VoxelHashGrid(points, cell_size=10.0)
    saved = save_voxel_grid(project, grid, cloud)
    assert saved is not None
    assert saved == grid_cache_path(project, 10.0)

    loaded = load_voxel_grid(project, points, cloud, 10.0)
    assert loaded is not None
    center = np.array([0.0, 0.0, 0.0])
    assert np.array_equal(
        np.sort(loaded.radius_indices(center, 7.0)),
        np.sort(grid.radius_indices(center, 7.0)),
    )


def test_preparation_rebuilds_both_caches_from_the_previous_voxel_rule(tmp_path):
    points = np.array([[0., 0., 0.], [49., 0., 0.], [98., 0., 0.]])
    cloud = _write_cloud(tmp_path, points)
    root = tmp_path / "project"
    scan = Scan("sample", str(cloud))
    scan_folder = scan_dir(root, scan.id)
    settings = load_settings(root)
    settings = replace(settings, detection=replace(settings.detection, local_radius_mm=49.))
    voxel, cap, backend = display_key(ViewSettings())
    options = {"voxel_size": voxel, "max_points": cap, "backend": backend}
    assert build_scan_caches(root, scan, settings=settings) == {"grid": "built", "display": "built", "n_points": 3}
    headers = (grid_cache_path(scan_folder, 49.) / "meta.json", display_cache_path(scan_folder, **options) / "meta.json")
    for path in headers:
        document = json.loads(path.read_bytes())
        del document["conditions"]["voxel_rule"]
        path.write_text(json.dumps(document), encoding="utf-8")
    before = [path.read_bytes() for path in headers]

    assert not voxel_grid_cache_fresh(scan_folder, cloud, 3, 49.)
    assert load_voxel_grid(scan_folder, points, cloud, 49.) is None
    assert load_display_xyz(scan_folder, 3, cloud, **options) is None
    assert [path.read_bytes() for path in headers] == before
    assert build_scan_caches(root, scan, settings=settings) == {"grid": "built", "display": "built", "n_points": 3}
    assert build_scan_caches(root, scan, settings=settings) == {"grid": "cached", "display": "cached", "n_points": 3}
    restored = load_voxel_grid(scan_folder, points, cloud, 49.)
    assert restored is not None
    assert sorted(restored.radius_indices([98., 0., 0.], 49.)) == [1, 2]
    assert load_display_xyz(scan_folder, 3, cloud, **options) is not None



@pytest.mark.parametrize("older", ["flat", "no-generation", "different-version"])
def test_legacy_caches_rebuild_from_source(tmp_path, older):
    points = np.array([[0., 0., 0.], [49., 0., 0.], [98., 0., 0.]])
    cloud = _write_cloud(tmp_path, points)
    root = tmp_path / "project"
    scan = Scan("sample", str(cloud))
    folder = scan_dir(root, scan.id)
    settings = load_settings(root)
    settings = replace(settings, detection=replace(settings.detection, local_radius_mm=49.))
    voxel, cap, backend = display_key(ViewSettings())
    options = {"voxel_size": voxel, "max_points": cap, "backend": backend}
    build_scan_caches(root, scan, settings=settings)
    display = display_cache_path(folder, **options) / "meta.json"
    grid = grid_cache_path(folder, 49.) / "meta.json"
    expected = load_display_xyz(folder, 3, cloud, **options)
    array = display.parent / "xyz.npy"
    np.save(array, expected + 700.0)
    for path, kind in ((display, "display_points"), (grid, "spatial_grid")):
        header = load_cache(path, kind, CACHE_VERSION)
        if older == "different-version":
            document = cache_document(kind, CACHE_VERSION - 1, header)
        else:
            header.pop("generation")
            document = header if older == "flat" else cache_document(kind, CACHE_VERSION, header)
        path.write_text(json.dumps(document))
    source_before = cloud.read_bytes()
    cache_before = [path.read_bytes() for path in (display, grid, array)]

    assert load_display_xyz(folder, 3, cloud, **options) is None
    assert load_voxel_grid(folder, points, cloud, 49.) is None
    assert [path.read_bytes() for path in (display, grid, array)] == cache_before

    assert build_scan_caches(root, scan, settings=settings) == {"grid": "built", "display": "built", "n_points": 3}
    np.testing.assert_array_equal(load_display_xyz(folder, 3, cloud, **options), expected)
    reopened = load_voxel_grid(folder, points, cloud, 49.)
    assert sorted(reopened.radius_indices([98., 0., 0.], 49.)) == [1, 2]
    assert not array.exists() and cloud.read_bytes() == source_before
    assert build_scan_caches(root, scan, settings=settings) == {"grid": "cached", "display": "cached", "n_points": 3}


def test_prepare_wide_cloud_keeps_display_and_leaves_grid_uncached(tmp_path):
    from cloudet.gui.mark.cloud_access import _GridJob, _build_index, read_cloud_for_browser
    from cloudet.gui.mark.render_panel import _plane_display_xyz

    points = np.array([[0., 0., 0.], [2. ** 32, 0., 0.], [0., 2. ** 32, 2. ** 32]])
    cloud = _write_cloud(tmp_path, points)
    root = tmp_path / "project"
    scan = Scan("sample", str(cloud))
    scan_folder = scan_dir(root, scan.id)
    configuration = display_key(ViewSettings())
    voxel, cap, backend = configuration
    options = {"voxel_size": voxel, "max_points": cap, "backend": backend}

    assert build_scan_caches(root, scan) == {"display": "built", "grid": "uncached", "n_points": 3}
    assert build_scan_caches(root, scan) == {"display": "cached", "grid": "uncached", "n_points": 3}
    np.testing.assert_array_equal(load_display_xyz(scan_folder, 3, cloud, **options), points)
    radius = load_settings(root).detection.local_radius_mm
    cell_size = VoxelHashGrid.cell_size_for_radius(radius)
    assert not grid_cache_path(scan_folder, cell_size).exists()
    opened = read_cloud_for_browser(cloud, scan_folder, configuration, radius)
    np.testing.assert_array_equal(opened.display, points)
    assert opened.grid is None
    grid, hit = _build_index(_GridJob(opened.points, cell_size, opened.source, scan_folder), lambda: False)
    assert not hit and not grid.cacheable
    assert grid.radius_indices(points[1], radius).tolist() == [1]
    np.testing.assert_array_equal(_plane_display_xyz(opened.points, np.arange(3), configuration), points)


def test_fingerprint_n_points_mismatch(tmp_path):
    random = np.random.default_rng(1)
    points = random.uniform(-10, 10, size=(1_000, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(points, cell_size=5.0), cloud)
    other = points[:-10]
    assert load_voxel_grid(project, other, cloud, 5.0) is None


def test_fingerprint_cell_size_mismatch(tmp_path):
    random = np.random.default_rng(2)
    points = random.uniform(-10, 10, size=(800, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(points, cell_size=10.0), cloud)
    assert load_voxel_grid(project, points, cloud, 4.0) is None
    assert load_voxel_grid(project, points, cloud, 10.0) is not None


def test_same_size_edit_invalidates_cache(tmp_path):
    """A cloud rewritten with the same size makes the cache stale."""
    random = np.random.default_rng(3)
    points = random.uniform(-10, 10, size=(500, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(points, cell_size=8.0), cloud)
    original_stat = cloud.stat()
    write_ply_xyz(cloud, points[::-1].copy())  # same size, other content
    os.utime(cloud, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))  # within the file system's time resolution: same mtime
    assert cloud.stat().st_mtime_ns == original_stat.st_mtime_ns and cloud.stat().st_size == original_stat.st_size
    assert load_voxel_grid(project, points, cloud, 8.0) is None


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
    original.rename(tmp_path / "original_cloud")
    assert not original.exists()
    return relocated / "proj", relocated / "cloud.ply", points, display


def test_relocated_cloud_keeps_grid_cache(relocated_cloud):
    project, cloud, points, _ = relocated_cloud
    assert voxel_grid_cache_fresh(project, cloud, len(points), 8.0)
    assert load_voxel_grid(project, points, cloud, 8.0) is not None


def test_relocated_cloud_keeps_display_cache(relocated_cloud):
    project, cloud, points, expected = relocated_cloud
    actual = load_display_xyz(project, len(points), cloud, voxel_size=1.0, max_points=500, backend="numpy")
    assert actual is not None and np.array_equal(actual, expected)


def test_absolute_cache_requires_rebuild(tmp_path):
    """A cache needs a content hash even if its source is still in place."""
    random = np.random.default_rng(8)
    points = random.uniform(-10, 10, size=(600, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    save_voxel_grid(project, VoxelHashGrid(points, cell_size=8.0), cloud)
    meta = grid_cache_path(project, 8.0) / "meta.json"
    doc = read_project_json(meta)
    doc.pop("content_sha1")
    token = doc.pop("generation")
    for attachment in meta.parent.glob(f"*.{token}.npy"):
        attachment.rename(attachment.with_name(attachment.name.replace(f".{token}", "")))
    original_stat = cloud.stat()
    doc |= {"source_path": str(cloud.resolve()), "mtime_ns": original_stat.st_mtime_ns}  # how it used to be written
    meta.write_text(json.dumps(doc))
    assert load_voxel_grid(project, points, cloud, 8.0) is None
    save_voxel_grid(project, VoxelHashGrid(points, cell_size=8.0), cloud)
    assert load_voxel_grid(project, points, cloud, 8.0) is not None


def test_corrupt_cache_returns_none(tmp_path):
    random = np.random.default_rng(5)
    points = random.uniform(-5, 5, size=(200, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    path = grid_cache_path(project, 10.0)
    path.mkdir(parents=True)
    (path / "meta.json").write_text("{not json", encoding="utf-8")
    assert load_voxel_grid(project, points, cloud, 10.0) is None


def test_missing_cache_returns_none(tmp_path):
    random = np.random.default_rng(4)
    points = random.uniform(-5, 5, size=(100, 3))
    cloud = _write_cloud(tmp_path, points)
    assert load_voxel_grid(tmp_path / "proj", points, cloud, 10.0) is None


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

    points = np.zeros((10, 3))
    cloud = _write_cloud(tmp_path, points)
    fingerprint = source_fingerprint(cloud, 10, 10.0)
    assert fingerprint["n_points"] == 10
    assert fingerprint["cell_size"] == 10.0
    assert fingerprint["size_bytes"] == cloud.stat().st_size
    assert fingerprint["content_sha1"] == cloud_identity(cloud)["content_sha1"]
    assert "source_path" not in fingerprint and "mtime_ns" not in fingerprint


def test_display_xyz_save_load_roundtrip(tmp_path):
    random = np.random.default_rng(6)
    points = random.uniform(-30, 30, size=(5_000, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    kwargs = dict(voxel_size=2.0, max_points=800, backend="numpy")
    display_points_xyz = display_xyz(points, **kwargs)
    saved = save_display_xyz(project, display_points_xyz, cloud, len(points), **kwargs)
    assert saved is not None
    assert saved == display_cache_path(project, **kwargs)
    loaded = load_display_xyz(project, len(points), cloud, **kwargs)
    assert loaded is not None
    assert np.array_equal(loaded, display_points_xyz)


def test_display_xyz_settings_mismatch(tmp_path):
    random = np.random.default_rng(7)
    points = random.uniform(-10, 10, size=(1_200, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    display_points_xyz = display_xyz(points, voxel_size=1.0, max_points=400, backend="numpy")
    save_display_xyz(
        project, display_points_xyz, cloud, len(points), voxel_size=1.0, max_points=400, backend="numpy"
    )
    assert load_display_xyz(
        project, len(points), cloud, voxel_size=2.0, max_points=400, backend="numpy"
    ) is None
    assert load_display_xyz(
        project, len(points), cloud, voxel_size=1.0, max_points=200, backend="numpy"
    ) is None
    assert load_display_xyz(
        project, len(points) - 10, cloud, voxel_size=1.0, max_points=400, backend="numpy"
    ) is None
    assert load_display_xyz(
        project, len(points), cloud, voxel_size=1.0, max_points=400, backend="numpy"
    ) is not None
    assert load_display_xyz(
        project, len(points), cloud, voxel_size=1.0, max_points=400, backend="open3d"
    ) is None


def test_read_keeps_unknown_archive(tmp_path):
    """Reading leaves an unrecognized archive in place."""
    random = np.random.default_rng(8)
    points = random.uniform(-5, 5, size=(100, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "proj"
    cache = project / "cache"
    cache.mkdir(parents=True)
    unrelated_archive = cache / "voxel_grid_c10.npz"
    unrelated_archive.write_bytes(b"PK" + b"\x00" * 100)
    assert load_voxel_grid(project, points, cloud, 10.0) is None
    assert unrelated_archive.exists()



def test_any_cloud_change_updates_identity(tmp_path):
    """Not a sample: a cloud of several MiB with points moved in its middle is another cloud.

    A change anywhere in a large cloud changes its identity.
    """
    random = np.random.default_rng(9)
    points = random.uniform(-100, 100, size=(400_000, 3))  # 9.6 MB
    cloud = _write_cloud(tmp_path, points)
    before = cloud_identity(cloud)
    moved = read_ply_xyz(cloud)
    moved[150_000:160_000] += 5.0
    write_ply_xyz(cloud, moved)
    assert cloud.stat().st_size == before["size_bytes"]
    assert cloud_identity(cloud) != before


@pytest.fixture
def cloud_identity_reads(tmp_path, monkeypatch):
    points = np.random.default_rng(10).uniform(-10, 10, size=(5_000, 3))
    cloud = _write_cloud(tmp_path, points)
    past = cloud.stat().st_mtime_ns - 10 * 10**9
    os.utime(cloud, ns=(past, past))
    stable_time = cloud.stat().st_ctime_ns + 2 * hashing.RACY_NS
    monkeypatch.setattr(hashing.time, "time_ns", lambda: stable_time)
    memo = tmp_path / "proj" / "cache"
    reads = []
    digest = hashing.file_digest

    def count_reads(path, **kwargs):
        reads.append(path)
        return digest(path, **kwargs)

    monkeypatch.setattr(hashing, "file_digest", count_reads)
    return cloud, memo, reads, cloud_identity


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
    points = np.random.default_rng(12).uniform(-10, 10, size=(3_000, 3))
    cloud = _write_cloud(tmp_path, points)
    memo = tmp_path / "proj" / "cache"
    first = cloud_identity(cloud, memo_dir=memo)  # just written: a racy record
    original_times = cloud.stat()
    write_ply_xyz(cloud, points[::-1].copy())
    os.utime(cloud, ns=(original_times.st_atime_ns, original_times.st_mtime_ns))
    assert cloud_identity(cloud, memo_dir=memo) != first


def test_cancel_after_thinning_blocks_cache(tmp_path, monkeypatch):
    """Cancelling after display decimation does not publish cache."""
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
    points = np.random.default_rng(7).uniform(-10., 10., (2_000, 3))
    cloud = _write_cloud(tmp_path, points)
    project = tmp_path / "project"
    stopped = False
    digest = hashing.file_digest

    def stop_during_digest(path, **options):
        nonlocal stopped
        stopped = True
        return digest(path, **options)

    monkeypatch.setattr(hashing, "file_digest", stop_during_digest)
    result = save_voxel_grid(project, VoxelHashGrid(points, cell_size=8.0), cloud, should_stop=lambda: stopped)

    assert result is None
    assert not project.exists()
