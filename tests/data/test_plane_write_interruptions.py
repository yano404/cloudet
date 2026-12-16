from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cloudet.data.mark_planes import files as plane_files
from cloudet.data.mark_planes import storage
from cloudet.mark.plane_model import DiskPlaneRepository
from tests.support.plane_storage_testbed import (
    Crash,
    assert_plane_complete,
    plane_record,
    load_plane_regions,
    open_saved_scan,
    owned_files,
    attachment_names,
    write_plane_records,
    file_snapshot,
)



def test_write_error_preserves_files(tmp_path, monkeypatch):
    """An exception while writing changes nothing."""
    plane_directory = write_plane_records(tmp_path)
    before = file_snapshot(plane_directory)
    m = open_saved_scan(tmp_path)
    for plane_id in (0, 1, 2):
        m.update_plane(plane_id, indices=np.arange(plane_id, plane_id + 20))
    m.delete_planes([2])
    real, n = storage.write_ply_xyz, {"calls": 0}

    def flaky(path, pts, *a, **k):
        n["calls"] += 1
        if n["calls"] == 2:
            raise OSError("disk full")
        return real(path, pts, *a, **k)

    monkeypatch.setattr(storage, "write_ply_xyz", flaky)
    with pytest.raises(OSError):
        m.save()
    assert file_snapshot(plane_directory) == before
    assert m.is_dirty()


@pytest.mark.parametrize("fail_at", [1, 2])
def test_partial_commit_keeps_groups_whole(tmp_path, monkeypatch, fail_at):
    """An exception while committing leaves each group whole."""
    plane_directory = write_plane_records(tmp_path)
    old = {plane_id: plane_record(plane_directory, plane_id) for plane_id in (0, 1, 2)}
    m = open_saved_scan(tmp_path)
    m.update_plane(0, indices=np.arange(30, 45))
    m.update_plane(1, indices=np.arange(50, 70))
    real, n = plane_files.os.replace, {"calls": 0}

    def flaky(a, b):
        if str(b).endswith(".json"):
            n["calls"] += 1
            if n["calls"] == fail_at:
                raise PermissionError("group json is open in another program")
        return real(a, b)

    monkeypatch.setattr(plane_files.os, "replace", flaky)
    with pytest.raises(PermissionError if fail_at == 1 else plane_files.PartialCommit):
        m.save()
    monkeypatch.setattr(plane_files.os, "replace", real)
    for plane_id in (0, 1, 2):
        assert_plane_complete(plane_directory, plane_id)
    loaded = load_plane_regions(tmp_path)
    new = {0: np.arange(30, 45), 1: np.arange(50, 70)}
    committed = [plane_id for plane_id in (0, 1) if plane_record(plane_directory, plane_id) != old[plane_id]]
    assert committed == [0, 1][: fail_at - 1]
    for plane_id in (0, 1):
        want = new[plane_id] if plane_id in committed else np.arange(10 * plane_id, 10 * plane_id + 10)
        np.testing.assert_array_equal(loaded[plane_id], want)
    assert m.is_dirty()
    m.save()
    loaded = load_plane_regions(tmp_path)
    for plane_id in (0, 1):
        np.testing.assert_array_equal(loaded[plane_id], new[plane_id])
        assert_plane_complete(plane_directory, plane_id)


def test_model_tracks_partial_publication(tmp_path, monkeypatch):
    """After a partial commit the model knows what reached the disk."""
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(0, name="B")
    new = m.add_plane(np.arange(60, 70))
    m.delete_planes([1])  # deletions commit after the writes: this one fails
    real = plane_files.os.replace

    def flaky(a, b):
        if Path(a).name == "plane_001.json":
            raise PermissionError("open in another program")
        return real(a, b)

    monkeypatch.setattr(plane_files.os, "replace", flaky)
    with pytest.raises(plane_files.PartialCommit) as e:
        m.save()
    monkeypatch.setattr(plane_files.os, "replace", real)
    assert e.value.committed == {0, new} and e.value.deleted == set()
    assert isinstance(e.value.cause, PermissionError)
    assert plane_record(plane_directory, 0)["name"] == "B" and (plane_directory / "plane_001.json").exists()
    assert m.is_dirty()
    m.update_plane(0, name="p0")  # back to what was there before the failed save
    m.delete_planes([new])        # a new group that did reach the disk
    m.save()
    assert plane_record(plane_directory, 0)["name"] == "p0"
    assert not (plane_directory / f"plane_{new:03d}.json").exists() and not (plane_directory / "plane_001.json").exists()
    assert [g.name for g in DiskPlaneRepository(tmp_path).load("s1").planes] == \
        [g.name for g in m.doc().planes] == ["p0", "p2"]


@pytest.fixture
def interrupted_group_write(tmp_path, monkeypatch):
    group_dir = write_plane_records(tmp_path)
    before = file_snapshot(group_dir)
    model = open_saved_scan(tmp_path)
    model.update_plane(0, indices=np.arange(30, 45))
    model.update_plane(1, indices=np.arange(50, 70))
    real_write = storage.write_ply_xyz
    calls = 0

    def crash(path, points, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise Crash
        return real_write(path, points, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "write_ply_xyz", crash)
        patch.setattr(plane_files, "_discard", lambda *args, **kwargs: None)  # A crash cannot clean up.
        with pytest.raises(Crash):
            model.save()
    abandoned = set(file_snapshot(group_dir)) - set(before)
    assert abandoned
    return tmp_path, group_dir, before, abandoned


def test_unfinished_write_reads_previous(interrupted_group_write):
    """Reading after an interrupted write uses the previous generation."""
    project, _, _, _ = interrupted_group_write
    loaded = {plane_id: indices.tolist() for plane_id, indices in load_plane_regions(project).items()}
    assert loaded == {plane_id: list(range(10 * plane_id, 10 * plane_id + 10)) for plane_id in (0, 1, 2)}


def test_reading_interruption_leaves_files(interrupted_group_write):
    """Reading after an interrupted write leaves files in place."""
    project, group_dir, before, abandoned = interrupted_group_write
    load_plane_regions(project)
    assert set(file_snapshot(group_dir)) - set(before) == abandoned


def test_next_save_cleans_partial_write(interrupted_group_write):
    """The next save removes the incomplete generation."""
    project, group_dir, _, abandoned = interrupted_group_write
    recovered = open_saved_scan(project)
    recovered.update_plane(2, name="other")
    recovered.save()
    assert not (set(file_snapshot(group_dir)) & abandoned)
    for plane_id in (0, 1, 2):
        assert_plane_complete(group_dir, plane_id)


def test_late_crash_loads_new_generation(tmp_path, monkeypatch):
    """A crash before old files are removed reads as new."""
    plane_directory = write_plane_records(tmp_path)
    old_files = owned_files(plane_directory, 1) - {"plane_001.json"}
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))

    def crash(*a, **k):
        raise Crash

    monkeypatch.setattr(plane_files, "_remove_old_files", crash)
    with pytest.raises(Crash):
        m.save()
    monkeypatch.undo()
    assert old_files <= owned_files(plane_directory, 1)
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))
    m2 = open_saved_scan(tmp_path)
    m2.update_plane(0, name="other")
    m2.save()
    assert not (old_files & owned_files(plane_directory, 1))
    assert_plane_complete(plane_directory, 1)


def test_cleanup_error_keeps_save(tmp_path, monkeypatch, caplog):
    """Old files that cannot be removed do not fail the save."""
    plane_directory = write_plane_records(tmp_path)
    old_files = owned_files(plane_directory, 1) - {"plane_001.json"}
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))
    real = Path.unlink

    def locked(self, *a, **k):
        if self.name in old_files:
            raise PermissionError("open in another program")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", locked)
    assert m.save() is True and not m.is_dirty()
    monkeypatch.undo()
    assert old_files <= owned_files(plane_directory, 1) and "could not be removed" in caplog.text
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))
    m2 = open_saved_scan(tmp_path)
    m2.update_plane(0, name="other")
    m2.save()
    assert_plane_complete(plane_directory, 1)


def test_attachments_precede_json(tmp_path, monkeypatch):
    """New files reach the disk before the json is replaced."""
    plane_directory = write_plane_records(tmp_path)
    events = []
    real_sync, real_replace = plane_files._sync_file, plane_files.os.replace
    monkeypatch.setattr(plane_files, "_sync_file", lambda p: (events.append(("sync", Path(p).name)), real_sync(p)))
    monkeypatch.setattr(plane_files.os, "replace",
                        lambda a, b: (events.append(("replace", Path(b).name)), real_replace(a, b)))
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))
    m.save()
    replaced_at = events.index(("replace", "plane_001.json"))
    synced = {n for kind, n in events[:replaced_at] if kind == "sync"}
    new = attachment_names(plane_directory, 1)
    tmp_json = [n for kind, n in events if kind == "sync" and n.endswith(".json.tmp")]
    assert new <= synced and tmp_json


def test_commit_sync_precedes_cleanup(tmp_path, monkeypatch):
    """A committed directory is synced before cleanup."""
    write_plane_records(tmp_path)
    events = []
    real_dir, real_replace, real_unlink = plane_files._sync_dir, plane_files.os.replace, Path.unlink
    monkeypatch.setattr(plane_files, "_sync_dir", lambda p: (events.append("sync dir"), real_dir(p)))
    monkeypatch.setattr(plane_files.os, "replace", lambda a, b: (events.append("replace"), real_replace(a, b)))
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (events.append("unlink"), real_unlink(self, *a, **k)))
    m = open_saved_scan(tmp_path)
    m.update_plane(1, indices=np.arange(50, 70))
    m.delete_planes([2])
    m.save()
    last_replace = max(i for i, e in enumerate(events) if e == "replace")
    first_unlink_after = min(i for i, e in enumerate(events) if e == "unlink" and i > last_replace)
    assert "sync dir" in events[last_replace:first_unlink_after]


def _replace_then(plane_directory, name, *, rename_first):
    real = plane_files.os.replace

    def broken(a, b):
        if Path(b).name == name:
            if rename_first:
                real(a, b)
            else:
                Path(b).unlink()  # the old name removed, the new one not given
            raise OSError("the disk went away")
        return real(a, b)

    return broken


def test_failed_replacement_recovers_pending(tmp_path, monkeypatch):
    """Exercise replacement on a filesystem that drops the old name before failing.

    A failed replacement recovers the complete pending record.
    """
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(0, name="B")
    m.update_plane(1, indices=np.arange(50, 70))
    monkeypatch.setattr(plane_files.os, "replace", _replace_then(plane_directory, "plane_001.json", rename_first=False))
    assert m.save() is True  # group 1 reads as saved, from its tmp: all of it reached the disk
    monkeypatch.undo()
    assert not (plane_directory / "plane_001.json").exists() and (plane_directory / "plane_001_s2.json.tmp").exists()
    assert (plane_directory / "plane_001_s1_indices.npy").exists()  # kept until the rename is finished
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))
    assert not m.is_dirty()
    m2 = open_saved_scan(tmp_path)
    m2.update_plane(2, name="x")
    m2.save()
    assert_plane_complete(plane_directory, 1)
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))


def test_post_rename_error_keeps_commit(tmp_path, monkeypatch):
    """A replacement that raises after renaming is committed."""
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(0, name="B")
    m.update_plane(1, indices=np.arange(50, 70))
    monkeypatch.setattr(plane_files.os, "replace", _replace_then(plane_directory, "plane_000.json", rename_first=True))
    with pytest.raises(plane_files.PartialCommit) as e:
        m.save()
    monkeypatch.undo()
    assert e.value.committed == {0}
    assert_plane_complete(plane_directory, 0)
    assert plane_record(plane_directory, 0)["name"] == "B"
    m.save()  # only group 1 is left to write
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))
    assert not m.is_dirty()


@pytest.mark.parametrize("damage", ["foreign plane", "inlier generation"])
def test_conflicting_attachment_names_leave_generations_untouched(tmp_path, monkeypatch, damage):
    directory = write_plane_records(tmp_path)
    model = open_saved_scan(tmp_path)
    model.update_plane(0, indices=np.arange(30, 45))
    path = directory / "plane_000.json"
    old_attachment = plane_record(directory, 0)["indices_file"]
    replace_file = plane_files.os.replace
    at_failure = None

    def replace_then_fail(source, destination):
        nonlocal at_failure
        replace_file(source, destination)
        if Path(destination) != path:
            return
        document = json.loads(path.read_bytes())
        body = document["body"]
        generation = plane_files.parse_name(body["indices_file"]).gen
        if damage == "foreign plane":
            body["indices_file"] = plane_files.file_name(1, generation, "indices")
        else:
            body["fit"] = {"plane": {
                "normal_xyz": [0., 0., 1.], "offset_mm": 0.,
                "inlier_indices_file": plane_files.file_name(0, generation + 1, "plane"),
            }}
        path.write_text(json.dumps(document))
        at_failure = file_snapshot(directory)
        raise OSError("interrupted after publication")

    monkeypatch.setattr(plane_files.os, "replace", replace_then_fail)
    with pytest.raises(plane_files.PartialCommit) as error:
        model.save()

    assert at_failure is not None
    assert error.value.unknown == {0}
    assert not error.value.committed
    assert old_attachment in at_failure
    assert file_snapshot(directory) == at_failure


def test_committed_generation_can_be_identified_without_its_attachment(tmp_path):
    directory = write_plane_records(tmp_path)
    path = directory / "plane_000.json"
    attachment = plane_record(directory, 0)["indices_file"]
    generation = plane_files.parse_name(attachment).gen
    (directory / attachment).unlink()

    assert plane_files.read_plane_generation(path, 0) == generation
    with pytest.raises(ValueError, match="missing"):
        plane_files.read_plane_record(directory, 0)


@pytest.fixture
def save_without_a_directory_sync(tmp_path, monkeypatch):
    group_dir = write_plane_records(tmp_path)
    old = owned_files(group_dir, 1) - {"plane_001.json"}
    model = open_saved_scan(tmp_path)
    model.update_plane(1, indices=np.arange(50, 70))
    with monkeypatch.context() as patch:
        patch.setattr(plane_files, "_sync_dir", lambda path: False)
        saved = model.save()
    return tmp_path, group_dir, old, model, saved


def test_late_sync_error_keeps_save(save_without_a_directory_sync):
    """Sync failure after commit keeps the save."""
    project, _, _, model, saved = save_without_a_directory_sync
    assert saved is True and not model.is_dirty()
    np.testing.assert_array_equal(load_plane_regions(project)[1], np.arange(50, 70))


def test_late_sync_error_defers_cleanup(caplog, save_without_a_directory_sync):
    """Sync failure after commit defers cleanup."""
    _, group_dir, old, model, _ = save_without_a_directory_sync
    assert old <= owned_files(group_dir, 1)
    assert any("could not be flushed" in record.message for record in caplog.get_records("setup"))
    model.update_plane(0, name="x")
    model.save()
    assert_plane_complete(group_dir, 1)


def test_tombstone_outlasts_all_group_files(tmp_path, monkeypatch):
    """D.

    A tombstone stays until every file of the group is gone.
    """
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.delete_planes([1, 2])
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("open"))
                        if self.name == "plane_002_s1.ply" else real(self, *a, **k))
    m.save()
    monkeypatch.undo()
    assert (plane_directory / "plane_002_s1.ply").exists() and list(plane_directory.glob("plane_002_s*.deleted"))
    assert open_saved_scan(tmp_path).doc().ids == (0,)
    m2 = open_saved_scan(tmp_path)
    m2.update_plane(0, name="x")
    m2.save()
    assert not any(plane_files.parse_name(p.name) for p in plane_directory.glob("plane_002*"))


def test_unreadable_commit_keeps_files(tmp_path, monkeypatch):
    """1: after the second rename fails, reading the first json back fails once: nothing of it is removed.

    A committed group whose json cannot be read back keeps its files.
    """
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(0, indices=np.arange(30, 45))
    m.update_plane(1, indices=np.arange(50, 70))
    real_replace, real_gen = plane_files.os.replace, plane_files.read_plane_generation

    def flaky(a, b):
        if Path(b).name == "plane_001.json":
            raise OSError("EIO")
        return real_replace(a, b)

    monkeypatch.setattr(plane_files.os, "replace", flaky)
    def unreadable_generation(path, plane_id):
        if plane_id == 0:
            raise OSError("EIO")
        return real_gen(path, plane_id)

    monkeypatch.setattr(plane_files, "read_plane_generation", unreadable_generation)
    with pytest.raises(plane_files.PartialCommit) as e:
        m.save()
    monkeypatch.undo()
    assert 0 in e.value.unknown and 1 not in e.value.committed
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[0], np.arange(30, 45))  # its new files are still there
    m.save()
    np.testing.assert_array_equal(load_plane_regions(tmp_path)[1], np.arange(50, 70))
    for plane_id in (0, 1, 2):
        assert_plane_complete(plane_directory, plane_id)


def test_post_commit_failure_keeps_save(tmp_path, monkeypatch):
    """2: removing the old files fails (the disk went away for a moment): the save is done.

    A failure after the commit is no failure of the save.
    """
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.update_plane(0, name="NEW")
    real_list, real_remove = plane_files._Folder.list, plane_files._remove_old_files

    def remove_with_the_disk_gone(*a, **k):
        plane_files._Folder.list = staticmethod(lambda g: (_ for _ in ()).throw(OSError("the disk went away")))
        try:
            return real_remove(*a, **k)
        finally:
            plane_files._Folder.list = real_list

    monkeypatch.setattr(plane_files, "_remove_old_files", remove_with_the_disk_gone)
    assert m.save() is True and not m.is_dirty()
    monkeypatch.undo()
    assert plane_record(plane_directory, 0)["name"] == "NEW"
    m.update_plane(0, name="p0")
    assert m.is_dirty()
    m.save()
    assert plane_record(plane_directory, 0)["name"] == "p0"
    assert_plane_complete(plane_directory, 0)


def test_partial_commit_tracks_deletion(tmp_path, monkeypatch):
    """A partial commit with a deletion is reflected in the model."""
    plane_directory = write_plane_records(tmp_path)
    m = open_saved_scan(tmp_path)
    m.delete_planes([1, 2])
    real = plane_files.os.replace

    def flaky(a, b):
        if Path(a).name == "plane_002.json":
            raise OSError("open in another program")
        return real(a, b)

    monkeypatch.setattr(plane_files.os, "replace", flaky)
    with pytest.raises(plane_files.PartialCommit) as e:
        m.save()
    monkeypatch.undo()
    assert e.value.deleted == {1} and not e.value.committed
    assert m.doc().deleted_ids() == (2,)  # group 1 is known gone: only group 2 is left to delete
    m.save()
    assert not (plane_directory / "plane_002.json").exists() and not (plane_directory / "plane_001.json").exists()
    assert [g.id for g in DiskPlaneRepository(tmp_path).load("s1").planes] == [0]
