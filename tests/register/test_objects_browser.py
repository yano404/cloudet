"""Track which saved Mark groups the Objects tree depends on."""

import numpy as np
import pytest

from cloudet.data.mark_planes import files as group_files
from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.mark.plane_model import DiskPlaneRepository, ProjectModel
from cloudet.register.object_tree import load_objects_browser


@pytest.fixture
def saved_groups(tmp_path):
    save_scans(tmp_path, ScanSet([Scan("side", "side.ply", fixed=True)]))
    coordinates = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.]])
    model = ProjectModel(DiskPlaneRepository(root=tmp_path, points_for=lambda _: coordinates))
    model.open_scan("side")
    plane = {"normal": [0., 0., 1.], "d": 0.}
    assigned = model.add_plane([0, 1, 2], name="plate", fit={"plane": plane})
    model.add_plane([0, 1, 2], name="unused", fit={"plane": plane})
    model.save("side")
    return tmp_path, model, assigned


def assign_plate(root, group):
    face = Face("plate", "Plate", sources=[Source("mark", "side", group)])
    save_objects(root, Objects([Obj("stand", "Stand", faces=[face])]))


def test_scene_includes_unassigned_planes(saved_groups, monkeypatch):
    """Unassigned plane records are available for the scene."""
    root, _, assigned = saved_groups
    assign_plate(root, assigned)
    read_plane_record = group_files.read_plane_record
    group_ids = []

    def record(folder, group, *args, **kwargs):
        group_ids.append(group)
        return read_plane_record(folder, group, *args, **kwargs)

    monkeypatch.setattr(group_files, "read_plane_record", record)
    load_objects_browser(root)

    assert set(group_ids) == {assigned, assigned + 1}


def test_unchanged_input_reuses_browser(saved_groups):
    """Unchanged inputs keep the same browser."""
    root, _, assigned = saved_groups
    assign_plate(root, assigned)
    first = load_objects_browser(root)

    assert load_objects_browser(root, first) is first


def test_object_edit_reuses_mark_sources(saved_groups):
    """Editing an object reuses the loaded mark sources."""
    root, _, assigned = saved_groups
    assign_plate(root, assigned)
    first = load_objects_browser(root)
    save_objects(root, Objects())

    second = load_objects_browser(root, first)

    assert second.surfaces is first.surfaces


def test_deleted_group_removes_mark_source(saved_groups):
    """Deleting the assigned group removes the mark source."""
    root, model, assigned = saved_groups
    assign_plate(root, assigned)
    first = load_objects_browser(root)
    assert first.mark_links == {("side", assigned): "plate"}

    model.delete_planes([assigned])
    model.save("side")

    assert load_objects_browser(root, first).mark_links == {}
