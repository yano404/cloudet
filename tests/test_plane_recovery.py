from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
from cloudet.data.mark_planes import files as plane_files
from support import read_project_json
from plane_storage_testbed import (
    Crash,
    PLANE_POINTS,
    assert_plane_complete,
    plane_record,
    load_plane_regions,
    open_saved_scan,
    write_plane_records,
    file_snapshot,
)


def test_json_lost_in_the_middle_of_replacing_reads_the_complete_tmp(tmp_path):
    """exFAT / Windows replace an existing name in two steps: the old json can be gone, the tmp still there."""
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))
    real = plane_files.os.replace

    def half(a, b):
        if Path(b).name == "plane_001.json":
            Path(b).unlink()
            raise Crash
        return real(a, b)

    plane_files.os.replace = half
    try:
        with pytest.raises(Crash):
            m.save()
    finally:
        plane_files.os.replace = real
    assert not (plane_directory / "plane_001.json").exists() and list(plane_directory.glob("plane_001_s2.json.tmp"))
    every = file_snapshot(plane_directory)
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))
    assert file_snapshot(plane_directory) == every  # reading writes nothing
    m2 = open_saved_scan(tmp_path)
    m2.update_plane(0, name="other")
    m2.save()
    assert (plane_directory / "plane_001.json").exists()
    assert_plane_complete(plane_directory, 1)
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))


@pytest.fixture
def incomplete_generation(tmp_path):
    groups = write_plane_records(tmp_path, plane_count=1)
    (groups / "plane_004_s1_indices.npy").write_bytes(b"\x93NUMPY")
    (groups / "plane_004_s1.json.tmp").write_text('{"plane_id": 4, "files": 2, "ply_fi', encoding="utf-8")
    return groups, open_saved_scan(tmp_path)


def test_an_incomplete_temporary_record_is_not_a_group(incomplete_generation):
    _, model = incomplete_generation
    assert model.doc().ids == (0,) and not model.doc().unreadable


def test_saving_clears_an_incomplete_temporary_record(incomplete_generation):
    groups, model = incomplete_generation
    model.update_plane(0, name="x")
    model.save()
    assert not list(groups.glob("plane_004*"))


def test_deleted_plane_stays_deleted_when_cleanup_stops(tmp_path, monkeypatch):
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.delete_planes([1, 2])
    monkeypatch.setattr(plane_files, "_remove_old_files", lambda *a, **k: (_ for _ in ()).throw(Crash()))
    with pytest.raises(Crash):
        m.save()
    monkeypatch.undo()
    assert not (plane_directory / "plane_002.json").exists() and list(plane_directory.glob("plane_002_s*.deleted"))
    assert open_saved_scan(tmp_path).doc().ids == (0,)
    m2 = open_saved_scan(tmp_path)
    m2.update_plane(0, name="x")
    m2.save()
    assert not any(plane_files.parse_name(p.name) for p in plane_directory.glob("plane_002*"))


def test_a_json_beside_a_tombstone_means_the_group_is_still_there(tmp_path):
    plane_directory = write_plane_records(tmp_path)
    (plane_directory / "plane_002_s9.deleted").write_text("{}", encoding="utf-8")
    m = open_saved_scan(tmp_path)
    assert m.doc().ids == (0, 1, 2)
    m.update_plane(0, name="x")
    m.save()
    assert not (plane_directory / "plane_002_s9.deleted").exists()
    assert_plane_complete(plane_directory, 2)


def test_a_new_groups_tmp_left_by_a_failed_save_never_becomes_the_group(tmp_path, monkeypatch):
    """A: a new group's whole tmp is written, a later group fails, the tmp cannot be removed (Windows)."""
    from cloudet.data.mark_planes.storage import stage_plane

    plane_directory = write_plane_records(tmp_path, plane_count=2)
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("open"))
                        if self.name.endswith(".json.tmp") else real(self, *a, **k))

    def stage(stager):
        stage_plane(stager.plane(9), 9, "p9", PLANE_POINTS[:5], np.arange(5), None, None)
        stage_plane(stager.plane(1), 1, "p1", PLANE_POINTS[:5], np.arange(5), None, None)
        raise OSError("disk full")

    with pytest.raises(OSError):
        plane_files.commit_planes(plane_directory.parent, stage, replaced={1, 9})
    monkeypatch.undo()
    assert (plane_directory / "plane_009_s1.json.tmp").exists() and not (plane_directory / "plane_009.json").exists()
    assert set(load_plane_regions(tmp_path)) == {0, 1}  # the failed save changed nothing readable
    m = open_saved_scan(tmp_path)
    m.update_plane(0, name="x")
    m.save()
    assert not list(plane_directory.glob("plane_009*")) and set(load_plane_regions(tmp_path)) == {0, 1}


def test_a_new_groups_whole_tmp_without_json_is_garbage(tmp_path):
    plane_directory = write_plane_records(tmp_path, plane_count=1)
    m = open_saved_scan(tmp_path)
    m.add_plane(np.arange(60, 70))
    m.save()
    (plane_directory / "plane_001.json").rename(plane_directory / "plane_001_s1.json.tmp")  # as if the commit never ran
    d = read_project_json(plane_directory / "plane_001_s1.json.tmp")
    assert d["replaces"] is None
    m2 = open_saved_scan(tmp_path)
    assert m2.doc().ids == (0,) and not m2.doc().unreadable
    m2.update_plane(0, name="x")
    m2.save()
    assert not list(plane_directory.glob("plane_001*"))


def test_only_the_newest_tmp_is_a_candidate(tmp_path):
    """E: an incomplete newest tmp beside an older whole one: unreadable, nothing removed."""
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))
    m.save()  # group 1: s2; keep a whole s2 tmp as if left, and an incomplete s3 one
    (plane_directory / "plane_001_s2.json.tmp").write_text(
        json.dumps(plane_record(plane_directory, 1) | {"replaces": 1}), encoding="utf-8")
    (plane_directory / "plane_001.json").unlink()
    np.save(plane_directory / "plane_001_s1_indices.npy", np.arange(10, 20))
    (plane_directory / "plane_001_s3.json.tmp").write_text("{ cut", encoding="utf-8")
    files = {p.name: p.read_bytes() for p in plane_directory.glob("plane_001*")}
    m2 = open_saved_scan(tmp_path)
    assert set(m2.doc().unreadable) == {1}
    m2.update_plane(0, name="x")
    m2.save()
    assert {p.name: p.read_bytes() for p in plane_directory.glob("plane_001*")} == files


def test_an_odd_tmp_hides_no_other_group(tmp_path):
    """4: a whole tmp of unexpected shape makes that one id unreadable or garbage, never a crash."""
    plane_directory = write_plane_records(tmp_path)
    d = plane_record(plane_directory, 1) | {"replaces": 1}
    d["fit"] = {"plane": {"normal": "not a normal", "d": 0.0}}
    (plane_directory / "plane_001.json").unlink()
    (plane_directory / "plane_001_s2.json.tmp").write_text(json.dumps(d), encoding="utf-8")
    m = open_saved_scan(tmp_path)
    assert set(m.doc().ids) == {0, 2}
    m.update_plane(0, name="x")
    m.save()
    assert plane_record(plane_directory, 0)["name"] == "x"


@pytest.fixture
def generation_missing_its_predecessor(tmp_path):
    groups = write_plane_records(tmp_path)
    model = open_saved_scan(tmp_path)
    model.update_plane(1, indices=np.arange(50, 70))
    model.save()
    record = plane_record(groups, 1) | {"replaces": 5}
    (groups / "plane_001.json").unlink()
    (groups / "plane_001_s2.json.tmp").write_text(json.dumps(record), encoding="utf-8")
    files = {path.name: path.read_bytes() for path in groups.glob("plane_001*")}
    return groups, files, open_saved_scan(tmp_path)


def test_the_missing_predecessor_makes_the_group_unreadable(generation_missing_its_predecessor):
    _, _, model = generation_missing_its_predecessor
    assert set(model.doc().unreadable) == {1}


def test_saving_another_group_keeps_the_unreadable_generation(generation_missing_its_predecessor):
    groups, files, model = generation_missing_its_predecessor
    model.update_plane(0, name="x")
    model.save()
    assert {path.name: path.read_bytes() for path in groups.glob("plane_001*")} == files


def test_a_tmp_without_the_files_marker_is_no_save_of_this_kind(tmp_path):
    plane_directory = write_plane_records(tmp_path)
    d = plane_record(plane_directory, 1) | {"replaces": 1}
    d.pop("files")
    (plane_directory / "plane_001.json").unlink()
    (plane_directory / "plane_001_s2.json.tmp").write_text(json.dumps(d), encoding="utf-8")
    m = open_saved_scan(tmp_path)
    assert 1 not in m.doc().ids
