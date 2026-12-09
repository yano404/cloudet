"""A saved legacy record can be restored with the data it refers to."""

import json

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.group_files import read_group
from cloudet.data.objects import Face, Objects, Source, load_objects, objects_path, save_objects
from cloudet.data.record_backups import restore_record_backup
from support import read_project_json, save_group


def test_restores_the_original_pick_region(tmp_path):
    root = tmp_path / "project"
    face = Face("f", "front", sources=[Source("pick", "scan", region=np.array([1, 2, 5]))])
    objects = Objects(unassigned=[face])
    path = save_objects(root, objects)
    path.write_text(json.dumps(read_project_json(path)))
    face.sources = [Source("pick", "scan", region=np.array([10, 12]))]
    save_objects(root, objects)

    restored = tmp_path / "restored"
    restore_record_backup(path.with_suffix(".v1.bak.json"), objects_path(restored))
    group = load_objects(restored).unassigned[0]
    np.testing.assert_array_equal(group.sources[0].region, [1, 2, 5])


def test_restores_the_original_group_points(tmp_path):
    root = tmp_path / "project"
    points = np.array([[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]])
    indices = np.array([5, 8, 10])
    path = save_group(root, 0, "plane", points, indices, None, None)
    path.write_text(json.dumps(read_project_json(path)))
    save_group(root, 0, "plane", points + 10, indices + 10, None, None)

    restored = tmp_path / "restored" / "groups"
    backup, = path.parent.glob("group_000.v*.bak.json")
    restore_record_backup(backup, restored / path.name)
    group = read_group(restored, 0)
    np.testing.assert_array_equal(read_ply_xyz(group.ply), points)
    np.testing.assert_array_equal(np.load(group.indices), indices)


def test_restore_can_retry_a_failed_publication(tmp_path, monkeypatch):
    from cloudet.data import record_backups

    path = save_group(tmp_path / "project", 0, "plane", np.eye(3), np.arange(3), None, None)
    path.write_text(json.dumps(read_project_json(path)))
    save_group(tmp_path / "project", 0, "plane", np.eye(3) + 1, np.arange(3) + 1, None, None)
    (backup,) = path.parent.glob("group_000.v*.bak.json")
    target = tmp_path / "restored" / path.name
    original = record_backups.write_atomic
    published = []

    def fail_on_record(dest, write, **options):
        if dest == target:
            raise OSError("publication stopped")
        published.append(original(dest, write, **options))
        return published[-1]

    with monkeypatch.context() as patch:
        patch.setattr(record_backups, "write_atomic", fail_on_record)
        with pytest.raises(OSError, match="publication stopped"):
            restore_record_backup(backup, target)

    assert published and all(not path.exists() for path in published)
    restore_record_backup(backup, target)
    np.testing.assert_array_equal(read_ply_xyz(read_group(target.parent, 0).ply), np.eye(3))


def test_imports_cones_with_a_previous_position_name(tmp_path):
    from cloudet.data.markers import load_markers
    from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
    from cloudet.register.polyworks_cones import read_polyworks_cones
    from cloudet.register.polyworks_import import preview_polyworks, save_polyworks_import

    save_scans(tmp_path, ScanSet([Scan("scan_1", "scan.ply", position="位置 1")]))
    export = tmp_path / "markers_位置 1.txt"
    export.write_text("P1-T1,1,2,3\n")
    preview = preview_polyworks(tmp_path, [export])
    plan = read_polyworks_cones(preview.proposals, preview.scans)
    save_polyworks_import(tmp_path, preview, preview.proposals, plan.observations)
    scan = load_scans(tmp_path).get("scan_1")
    (cone,) = load_markers(tmp_path).observations
    assert cone.position_id == scan.position_id and scan.position_id



def test_migration_keeps_the_old_group_attachments(tmp_path):
    from cloudet.cli import main

    root = tmp_path / "project"
    points = np.array([[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]])
    indices = np.array([5, 8, 10])
    path = save_group(root, 0, "plane", points, indices, None, None)
    old = read_project_json(path)
    old["fit"] = {"planes": [{"abcd": [0., 0., 1., -1.]}]}
    path.write_text(json.dumps(old))
    assert main(["migrate", str(root)]) == 0
    save_group(root, 0, "plane", points + 10, indices + 10, None, None)

    backup, = path.parent.glob("group_000.v*.bak.json")
    restored = tmp_path / "restored" / "groups"
    restore_record_backup(backup, restored / path.name)
    group = read_group(restored, 0)
    np.testing.assert_array_equal(read_ply_xyz(group.ply), points)
    np.testing.assert_array_equal(np.load(group.indices), indices)
