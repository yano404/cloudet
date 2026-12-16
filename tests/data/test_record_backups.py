"""A current record can be restored with the data it refers to."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.files import copy_atomic, file_digest, track_publications, write_json_atomic
from cloudet.data.mark_planes.files import read_plane_record, scan_planes_folder
from cloudet.data.markers import load_markers
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_records import object_region_attachments
from cloudet.data.record_backups import restore_record_backup
from cloudet.data.records import previous_record_path
from cloudet.data.scans import DevicePosition, Scan, ScanSet, load_scans, save_scans
from cloudet.register.polyworks_cones import apply_mappings, read_polyworks_cones
from cloudet.register.polyworks_import import preview_polyworks, save_polyworks_import
from tests.support.project_records import read_project_json, save_plane


def _backup(path, attachments):
    backup = previous_record_path(path)
    folder = backup.with_suffix(".files")
    digests = {}
    for source in attachments:
        relative = source.resolve().relative_to(path.parent.resolve())
        dest = folder / relative
        copy_atomic(source, dest)
        digests[relative.as_posix()] = file_digest(dest)
    write_json_atomic(folder / "attachments.json", digests)
    copy_atomic(path, backup)
    return backup


def test_restores_the_original_pick_region(tmp_path):
    root = tmp_path / "project"
    face = Face("f", "front", sources=[Source("pick", "scan", region=np.array([1, 2, 5]))])
    objects = Objects(unassigned=[face])
    path = save_objects(root, objects)
    backup = _backup(path, object_region_attachments(path, read_project_json(path)))
    face.sources = [Source("pick", "scan", region=np.array([10, 12]))]
    save_objects(root, objects)

    restored = tmp_path / "restored"
    restore_record_backup(backup, objects_path(restored))
    group = load_objects(restored).unassigned[0]
    np.testing.assert_array_equal(group.sources[0].region, [1, 2, 5])


@pytest.fixture
def backed_up_plane(tmp_path):
    root = tmp_path / "project"
    points = np.array([[0., 0., 2.], [1., 0., 2.], [0., 1., 2.]])
    indices = np.array([1, 4, 8])
    save_plane(root, 0, "front", points, indices, coarse_plane=None, clicked=None)
    plane = read_plane_record(root / "planes", 0)
    attachments = [plane.source.parent / name for name in plane.names if name != plane.source.name]
    backup = _backup(plane.source, attachments)
    target = tmp_path / "restored" / "planes" / plane.source.name
    return backup, target, points, indices


def test_restores_the_original_plane_points(backed_up_plane):
    backup, target, points, indices = backed_up_plane

    restore_record_backup(backup, target)

    restored = read_plane_record(target.parent, 0)
    np.testing.assert_array_equal(read_ply_xyz(restored.ply), points)
    np.testing.assert_array_equal(np.load(restored.indices), indices)
    assert restored.source.read_bytes() == backup.read_bytes()


def test_restore_retries_failed_publication(backed_up_plane):
    """Restore can retry a failed publication."""
    backup, target, points, indices = backed_up_plane
    published = []

    def fail_on_record(_source, dest):
        if dest == target:
            raise OSError("publication stopped")
        if dest.parent == target.parent and not dest.name.startswith("."):
            published.append(dest)

    with track_publications(fail_on_record):
        with pytest.raises(OSError, match="publication stopped"):
            restore_record_backup(backup, target)

    assert published and all(not path.exists() for path in published)
    assert scan_planes_folder(target.parent) == ([], {})
    original = previous_record_path(backup.with_name(target.name))
    assert original == backup and original.is_file()

    restore_record_backup(original, target)

    planes, unreadable = scan_planes_folder(target.parent)
    assert not unreadable
    restored, = planes
    np.testing.assert_array_equal(read_ply_xyz(restored.ply), points)
    np.testing.assert_array_equal(np.load(restored.indices), indices)


def test_imports_cones_for_a_saved_position(tmp_path):
    position = DevicePosition.create("位置 1", "setup")
    save_scans(tmp_path, ScanSet([Scan("scan_1", "scan.ply", position_id=position.id)], (position,)))
    export = tmp_path / "markers_位置 1.txt"
    export.write_text("P1-T1,1,2,3\n")
    preview = preview_polyworks(tmp_path, [export])
    plan = read_polyworks_cones(preview.proposals, preview.scans)
    save_polyworks_import(tmp_path, preview, preview.proposals, plan.observations)
    scan = load_scans(tmp_path).get("scan_1")
    (cone,) = load_markers(tmp_path).observations
    assert cone.position_id == scan.position_id == position.id
    assert cone.xyz == (1., 2., 3.)

    renamed = replace(position, name="Left arm")
    save_scans(tmp_path, ScanSet([scan], (renamed,)))
    export.write_text("P1-T1,4,5,6\n")
    preview = preview_polyworks(tmp_path, [export])
    proposal, = preview.proposals
    assert (proposal.position_id, proposal.position, proposal.scan_ids) == (position.id, "Left arm", ("scan_1",))
    plan = read_polyworks_cones(preview.proposals, preview.scans)
    save_polyworks_import(tmp_path, preview, preview.proposals, plan.observations)
    (updated,) = load_markers(tmp_path).observations
    assert updated.position_id == position.id
    assert updated.xyz == (4., 5., 6.)


def test_polyworks_uses_the_matched_position_id(tmp_path):
    left = DevicePosition("left", "位置 1")
    right = DevicePosition("right", "left")
    scans = ScanSet([Scan("scan_1", "left.ply", position_id=left.id),
                     Scan("scan_2", "right.ply", position_id=right.id)], (left, right))
    save_scans(tmp_path, scans)
    export = tmp_path / "markers_位置 1.txt"
    for index in (1, 2):
        export.write_text(f"P1-T1,{index},2,3\n")
        preview = preview_polyworks(tmp_path, [export])
        proposal, = preview.proposals
        assert (proposal.position_id, proposal.scan_ids) == ("left", ("scan_1",))
        plan_scans, bound = apply_mappings(preview.scans, preview.proposals)
        observations = read_polyworks_cones(bound, plan_scans).observations
        save_polyworks_import(tmp_path, preview, bound, observations)
        saved = load_scans(tmp_path)
        assert saved.position_bindings() == {"scan_1": "left", "scan_2": "right"}
        cone, = load_markers(tmp_path).observations
        assert (cone.scan, cone.position_id, cone.xyz) == ("scan_1", "left", (float(index), 2., 3.))
        if index == 1:
            save_scans(tmp_path, replace(saved, positions=(replace(saved.positions[0], name="Renamed"), saved.positions[1])))


def test_polyworks_creates_a_position_for_a_new_export_name(tmp_path):
    saved = DevicePosition("left", "Renamed")
    scans = ScanSet([Scan("linked", "left.ply", position_id=saved.id), Scan("scan_1", "other.ply")], (saved,))
    save_scans(tmp_path, scans)
    export = tmp_path / "markers_位置 1.txt"
    export.write_text("P1-T1,1,2,3\n")
    preview = preview_polyworks(tmp_path, [export])
    proposal, = preview.proposals
    assert (proposal.position_id, proposal.position, proposal.scan_ids) == ("", "位置 1", ("scan_1",))
    plan_scans, bound = apply_mappings(preview.scans, preview.proposals)
    observations = read_polyworks_cones(bound, plan_scans).observations
    save_polyworks_import(tmp_path, preview, bound, observations)
    attached, = load_markers(tmp_path).observations
    assert attached.position_id != saved.id and attached.scan == "scan_1"
    assert load_scans(tmp_path).position_bindings() == {"linked": saved.id, "scan_1": attached.position_id}
