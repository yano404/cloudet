"""A saved legacy record can be restored with the data it refers to."""


import json
import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.formats import SCANS
from cloudet.migrate.mark_plane_conversion import convert_mark_planes
from cloudet.data.mark_planes.files import read_plane_record
from cloudet.migrate.previous_mark_records import previous_mark_records
from cloudet.migrate.project_formats import migrate_project
from tests.migrate.test_mark_plane_conversion import _old_group
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.record_backups import restore_record_backup
from tests.support.project_records import read_project_json, write_project_record


def test_restores_the_original_pick_region(tmp_path):
    root = tmp_path / "project"
    face = Face("f", "front", sources=[Source("pick", "scan", region=np.array([1, 2, 5]))])
    objects = Objects(unassigned=[face])
    path = save_objects(root, objects)
    path.write_text(json.dumps(read_project_json(path)))
    migrate_project(root)
    face.sources = [Source("pick", "scan", region=np.array([10, 12]))]
    save_objects(root, objects)

    restored = tmp_path / "restored"
    restore_record_backup(path.with_suffix(".v1.bak.json"), objects_path(restored))
    migrate_project(restored)
    group = load_objects(restored).unassigned[0]
    np.testing.assert_array_equal(group.sources[0].region, [1, 2, 5])


def test_restores_the_original_group_points(tmp_path):
    root = tmp_path / "project"
    path = _old_group(root, 0, [1.0], old_coefficients=True)
    original, = previous_mark_records(root)
    points, indices = read_ply_xyz(original.ply), np.load(original.indices)
    migrate_project(root)
    backup, = path.parent.glob("group_000.v*.bak.json")
    restored = tmp_path / "restored"
    restore_record_backup(backup, restored / "groups" / path.name)
    convert_mark_planes(restored)
    plane = read_plane_record(restored / "planes", 0)
    np.testing.assert_array_equal(read_ply_xyz(plane.ply), points)
    np.testing.assert_array_equal(np.load(plane.indices), indices)


def test_restore_retries_failed_publication(tmp_path):
    """Restore can retry a failed publication."""
    from cloudet.data.files import track_publications

    root = tmp_path / "project"
    path = _old_group(root, 0, [1.0], old_coefficients=True)
    migrate_project(root)
    backup, = path.parent.glob("group_000.v*.bak.json")
    target = tmp_path / "restored" / "groups" / path.name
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
    restore_record_backup(backup, target)
    assert len(previous_mark_records(target.parent.parent)) == 1


def test_old_position_name_can_import_cones(tmp_path):
    """Imports cones with a previous position name."""
    from cloudet.data.markers import load_markers
    from cloudet.data.scans import load_scans
    from cloudet.register.polyworks_cones import read_polyworks_cones
    from cloudet.register.polyworks_import import preview_polyworks, save_polyworks_import

    write_project_record(tmp_path / "scans.json", SCANS,
                         {"scans": [{"id": "scan_1", "cloud": "scan.ply", "position": "位置 1"}]})
    migrate_project(tmp_path)
    export = tmp_path / "markers_位置 1.txt"
    export.write_text("P1-T1,1,2,3\n")
    preview = preview_polyworks(tmp_path, [export])
    plan = read_polyworks_cones(preview.proposals, preview.scans)
    save_polyworks_import(tmp_path, preview, preview.proposals, plan.observations)
    scan = load_scans(tmp_path).get("scan_1")
    (cone,) = load_markers(tmp_path).observations
    assert cone.position_id == scan.position_id and scan.position_id
