"""Review block reads preserve the original file reader's points."""

import json
import os
from dataclasses import replace

import numpy as np
import pytest

from cloudet.core import plyio
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.core.se3 import so3_exp
from cloudet.data.block_cache import blocks_dir, build_blocks, has_source_blocks
from cloudet.data.files import FileLock
from cloudet.data.formats import cache_document, load_cache
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import RegistrationParams
from cloudet.register import overlap_residuals
from cloudet.register.overlap_cache import capture_overlap_cloud, prepare_overlap_points
from cloudet.register.overlap_faces import FacesFound, OverlapFace
from cloudet.register.overlap_residuals import face_residual_key
from cloudet.register.overlap_review import OverlapGeometry, OverlapLook, review_start_message, shared_overlap_faces
from cloudet.register.review_blocks import ReviewBlocks
from cloudet.surfaces import face_crops
from cloudet.surfaces.face_crops import CropCache, FaceSlab, SlabBlockRead, read_crop, read_slab


# Typical easting and northing in a national grid, in exported millimetres.
GRID_OFFSET_MM = (500_000_000.0, 300_000_000.0, 120_000.0)


@pytest.fixture
def cloud(tmp_path):
    path = tmp_path / "side.ply"
    points = np.random.default_rng(17).uniform(-300.0, 300.0, (20_000, 3))
    write_ply_xyz(path, points)
    save_scans(tmp_path, ScanSet([Scan("side", "side.ply", fixed=True)]))
    return path


@pytest.fixture
def placement():
    transform = np.eye(4)
    transform[:3, :3] = so3_exp(np.array([0.2, -0.1, 0.4]))
    transform[:3, 3] = (20.0, -5.0, 11.0)
    return transform


def test_residual_key_tracks_cloud_version(placement):
    face = OverlapFace((0., 0., 1.), 1, (0., 0., 0.))
    found = FacesFound([face], 1, np.zeros((1, 3)), np.zeros(1, dtype=int))
    before = OverlapLook("source", "target", placement, found, source_version="one")
    after = replace(before, source_version="two")

    assert face_residual_key(before, 0, placement, 2.) != face_residual_key(after, 0, placement, 2.)


@pytest.mark.parametrize("offset", [
    pytest.param(None, id="near-origin"),
    pytest.param(GRID_OFFSET_MM, id="national-grid"),
    pytest.param(tuple(-component for component in GRID_OFFSET_MM), id="negative-grid"),
])
def test_cube_keeps_source_precision(cloud, placement, offset):
    """Cube matches file at source precision."""
    if offset is not None:
        write_ply_xyz(cloud, read_ply_xyz(cloud) + offset)
        placement[:3, 3] -= placement[:3, :3] @ offset
    blocks = build_blocks(cloud.parent, "side", cloud, block_mm=40.0)
    centre = [22.0, -50.0, 1.0]
    source = read_crop(cloud, "side", placement, centre, 175.0)
    cached = read_crop(cloud, "side", placement, centre, 175.0, blocks=blocks, exact_blocks=True)
    assert cached.via == "blocks"
    assert cached.index.size > 0
    np.testing.assert_array_equal(cached.index, source.index)
    assert cached.points.tobytes() == source.points.tobytes()


def test_slab_keeps_acquisition_order(cloud, placement):
    """Slab matches file in acquisition order."""
    blocks = build_blocks(cloud.parent, "side", cloud, block_mm=40.0)
    slab = FaceSlab(np.zeros(3), np.array([0., 0., 1.]), np.eye(3)[:2], ((-130., 180.), (-80., 95.)), 7.)
    args = cloud, "side", placement, slab
    source = read_slab(*args)
    cached = read_slab(*args, block_read=SlabBlockRead(blocks, exact=True))
    assert cached.via == "blocks"
    assert cached.index.size > 0
    np.testing.assert_array_equal(cached.index, source.index)
    assert cached.points.tobytes() == source.points.tobytes()


def _use_unverified_block_header(root, *, origin=None):
    header = blocks_dir(root, "side") / "blocks.json"
    record = load_cache(header, "scan_blocks", 2)
    record.pop("verified_cell_range")
    if origin is not None:
        record["origin"] = origin
    header.write_text(json.dumps(cache_document("scan_blocks", 2, record)))


@pytest.mark.parametrize("unsafe_blocks", [False, True], ids=["missing", "old-overflowing-grid"])
def test_unusable_blocks_fall_back_to_file(cloud, placement, unsafe_blocks):
    """Missing or unsafe blocks leave the project unchanged during a file read."""
    root = cloud.parent
    if unsafe_blocks:
        write_ply_xyz(cloud, read_ply_xyz(cloud) + GRID_OFFSET_MM)
        placement[:3, 3] -= placement[:3, :3] @ GRID_OFFSET_MM
        build_blocks(root, "side", cloud)
        _use_unverified_block_header(root, origin=[0.0, 0.0, 0.0])
    before = {path.relative_to(root): path.stat().st_mtime_ns for path in root.rglob("*")}
    cache = CropCache(exact_blocks=True)
    assert cache.get(root, "side", placement, [0., 0., 0.]).via == "file"
    assert {path.relative_to(root): path.stat().st_mtime_ns for path in root.rglob("*")} == before


def test_crop_uses_captured_path(cloud, placement):
    root = cloud.parent
    replacement = root / "replacement.ply"
    write_ply_xyz(replacement, np.array([[1000., 1000., 1000.]]))
    save_scans(root, ScanSet([Scan("side", replacement.name, fixed=True)]))
    cache = CropCache(cloud_paths={"side": cloud})

    assert len(cache.get(root, "side", placement, [0., 0., 0.]).points) > 0


def test_large_working_crop_is_not_retained(cloud, placement):
    build_blocks(cloud.parent, "side", cloud)
    cache = CropCache(exact_blocks=True, max_block_points=100)
    crop = cache.get(cloud.parent, "side", placement, [0., 0., 0.])
    assert len(crop.points) > 100
    assert cache.points() == 0


def test_missing_block_notice_names_scan(cloud):
    """Notice identifies the scan without blocks."""
    root = cloud.parent
    build_blocks(root, "side", cloud)
    assert has_source_blocks(root, "side")
    look = OverlapLook("other", "side", np.eye(4), None)
    message = review_start_message(root, look, 0, "joint")
    assert "point files for other." in message


def test_rebuild_keeps_plane_crop(cloud, placement):
    """Rebuilding rounded blocks preserves plane crop."""
    root = cloud.parent
    blocks = build_blocks(root, "side", cloud, block_mm=40.0)
    header = blocks.directory / "blocks.json"
    record = load_cache(header, "scan_blocks", 2)
    positions = np.repeat(np.arange(len(blocks.keys)), blocks.counts)
    relative = (blocks.xyz - blocks.corner(positions)).astype(np.float32)
    np.save(blocks.directory / record["files"]["xyz"], relative)
    record["version"] = 1
    header.write_text(json.dumps(cache_document("scan_blocks", 1, record)))
    centre = [22.0, -50.0, 1.0]
    before = CropCache(exact_blocks=True).get(root, "side", placement, centre, 175.0)

    upgraded = build_blocks(root, "side", cloud, block_mm=40.0)
    assert upgraded.has_source_coordinates
    after = CropCache(exact_blocks=True).get(root, "side", placement, centre, 175.0)

    np.testing.assert_array_equal(before.index, after.index)
    assert before.points.tobytes() == after.points.tobytes()


def test_first_review_keeps_precision(cloud, placement):
    """The first review keeps source precision."""
    root = cloud.parent
    centre = [22., -50., 1.]
    source = read_crop(cloud, "side", placement, centre, 175.)
    cache = CropCache(exact_blocks=True, prepare_blocks=ReviewBlocks(True).prepare)
    cached = cache.get(root, "side", placement, centre, 175.)

    np.testing.assert_array_equal(cached.index, source.index)
    np.testing.assert_array_equal(cached.points, source.points)


@pytest.mark.parametrize("unverified", [False, True], ids=["checked", "old-valid-grid"])
def test_later_review_avoids_ply_decode(cloud, placement, monkeypatch, unverified):
    """A later review reads blocks without decoding the ply."""
    root = cloud.parent
    first = CropCache(exact_blocks=True, prepare_blocks=ReviewBlocks(True).prepare)
    first.get(root, "side", placement, [0., 0., 0.])
    if unverified:
        _use_unverified_block_header(root)

    def unexpected_read(*_args, **_kwargs):
        pytest.fail("the source was decoded again")

    monkeypatch.setattr(plyio, "iter_ply_xyz", unexpected_read)
    monkeypatch.setattr(plyio, "read_ply_xyz_in_box", unexpected_read)
    later = CropCache(exact_blocks=True, prepare_blocks=ReviewBlocks(True).prepare)
    assert later.get(root, "side", placement, [0., 0., 0.]).via == "blocks"


def test_read_only_creates_no_blocks(cloud, placement):
    """Read only review does not create blocks."""
    root = cloud.parent
    before = set(root.rglob("*"))
    cache = CropCache(exact_blocks=True, prepare_blocks=ReviewBlocks(False).prepare)
    cache.get(root, "side", placement, [0., 0., 0.])

    assert set(root.rglob("*")) == before


def test_active_writer_blocks_cache_creation(cloud, placement):
    """A busy writer leaves review blocks unwritten."""
    root = cloud.parent
    writer = FileLock(root / ".cloudet-write.lock")
    assert writer.acquire(wait=False)
    try:
        cache = CropCache(exact_blocks=True, prepare_blocks=ReviewBlocks(True).prepare)
        cache.get(root, "side", placement, [0., 0., 0.])
    finally:
        writer.release()

    assert not has_source_blocks(root, "side")
    assert not list(blocks_dir(root, "side").glob("*.npy"))


def test_replacement_invalidates_cube(cloud, placement):
    root = cloud.parent
    build_blocks(root, "side", cloud, block_mm=40.0)
    cache = CropCache(exact_blocks=True)
    centre = [22.0, -50.0, 1.0]
    cached = cache.get(root, "side", placement, centre, 175.0)
    assert cached.via == "blocks"
    original = cloud.stat()
    replacement = root / "replacement.ply"
    write_ply_xyz(replacement, read_ply_xyz(cloud) + [0., 0., 0.5])
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(cloud)
    fresh = read_crop(cloud, "side", placement, centre, 175.0)

    updated = cache.get(root, "side", placement, centre, 175.0)

    np.testing.assert_array_equal(updated.index, fresh.index)
    np.testing.assert_array_equal(updated.points, fresh.points)


def test_replacement_during_read_is_refused(cloud, placement, monkeypatch):
    raw_read = face_crops.read_ply_xyz_in_box
    replacement = cloud.with_name("replacement.ply")
    write_ply_xyz(replacement, read_ply_xyz(cloud) + 0.25)

    def replace_after_read(path, inside):
        points = raw_read(path, inside)
        replacement.replace(path)
        return points

    monkeypatch.setattr(face_crops, "read_ply_xyz_in_box", replace_after_read)

    with pytest.raises(CalculationRefused, match="scan points changed"):
        read_crop(cloud, "side", placement, [0., 0., 0.], 175.0)


@pytest.fixture
def overlap_points_project(tmp_path):
    scans = ScanSet([Scan("source", "source.ply"), Scan("target", "target.ply")])
    save_scans(tmp_path, scans)
    coordinates = 0.22 + np.arange(72) * 0.72
    x, y = np.meshgrid(coordinates, coordinates)
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    voxel = 0.08
    for scan in scans:
        _replace_overlap_points(tmp_path, scan, points, voxel)
    geometry = OverlapGeometry("source", "target", np.eye(4))
    look = shared_overlap_faces(tmp_path, RegistrationParams(voxel_mm=voxel), scans, geometry, {})
    assert len(look.found.faces) == 1, look.why
    transforms = {scan.id: np.eye(4) for scan in scans}
    return tmp_path, scans.get("source"), points, look, transforms, voxel


def _replace_overlap_points(root, scan, points, voxel):
    write_ply_xyz(root / scan.cloud, points)
    prepare_overlap_points(root, scan, voxel, capture_overlap_cloud(root, scan))


def test_residual_refuses_a_changed_patch(overlap_points_project):
    root, source, points, look, transforms, voxel = overlap_points_project
    assert overlap_residuals.measure_face_residuals(root, look, transforms, voxel, {}, {}) == {0: (0., 0.)}
    _replace_overlap_points(root, source, points + (0., 0., 0.5), voxel)

    with pytest.raises(CalculationRefused, match="point files changed"):
        overlap_residuals.measure_face_residuals(root, look, transforms, voxel, {}, {})


def test_changed_points_leave_cache_intact(overlap_points_project, monkeypatch):
    root, source, points, look, transforms, voxel = overlap_points_project
    read = overlap_residuals.read_overlap_points

    def changed_on_read(project, scan, voxel_mm):
        result = read(project, scan, voxel_mm)
        if scan == source:
            _replace_overlap_points(project, scan, points + (0., 0., 0.5), voxel_mm)
        return result

    monkeypatch.setattr(overlap_residuals, "read_overlap_points", changed_on_read)
    cache, clouds = {}, {}
    with pytest.raises(CalculationRefused, match="point files changed"):
        overlap_residuals.measure_face_residuals(root, look, transforms, voxel, cache, clouds)

    assert (cache, clouds) == ({}, {})
