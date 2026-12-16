"""Editing rights and recovery across project records."""

import errno
import json
import os
from pathlib import Path

import pytest

import cloudet.data.project_updates as updates
from cloudet.cli import main
from cloudet.data.files import (
    PROJECT_UPDATE_DIR, PROJECT_UPDATE_MANIFEST, InterruptedProjectUpdate, project_reader, remove_file, write_atomic,
)
from cloudet.data.presence import ProjectPresence, project_cli_writer
from cloudet.data.project_updates import capture_project_edit, project_update, recover_project_update
from cloudet.data.scans import ScanSet, save_scans
from tests.support.project_records import leave_interrupted_update


def test_rollback_restores_the_prior_records(tmp_path):
    scans = tmp_path / "scans.json"
    markers = tmp_path / "markers.json"
    scans.write_bytes(b"prior scans")
    with pytest.raises(OSError, match="interrupted"):
        with project_update(tmp_path, (scans, markers)):
            write_atomic(scans, lambda handle: handle.write(b"new scans"))
            write_atomic(markers, lambda handle: handle.write(b"new markers"))
            raise OSError("interrupted")
    assert (scans.read_bytes(), markers.exists()) == (b"prior scans", False)


@pytest.fixture
def editing_records(tmp_path):
    scans = tmp_path / "scans.json"
    markers = tmp_path / "markers.json"
    scans.write_bytes(b"prior scans")
    with capture_project_edit(tmp_path) as edit, project_update(tmp_path, (scans, markers)):
        write_atomic(scans, lambda handle: handle.write(b"new scans"))
        write_atomic(markers, lambda handle: handle.write(b"new markers"))
    return edit, scans, markers


def test_restoring_reverts_the_whole_write(editing_records):
    edit, scans, markers = editing_records

    edit.restore_records(undo=True)

    assert scans.read_bytes() == b"prior scans"
    assert not markers.exists()


def test_reapplying_recreates_new_records(editing_records):
    edit, scans, markers = editing_records
    edit.restore_records(undo=True)

    edit.restore_records(undo=False)

    assert scans.read_bytes() == b"new scans"
    assert markers.read_bytes() == b"new markers"


def test_refuses_to_replace_an_external_edit(editing_records):
    edit, scans, markers = editing_records
    markers.write_bytes(b"other markers")

    with pytest.raises(InterruptedProjectUpdate, match="markers.json changed"):
        edit.restore_records(undo=True)

    assert scans.read_bytes() == b"new scans"
    assert markers.read_bytes() == b"other markers"


def test_cleanup_tolerates_missing_os_file(tmp_path, monkeypatch):
    """Cleanup accepts a vanished appledouble file."""
    record = tmp_path / "scans.json"
    record.write_bytes(b"before")
    unlink = os.unlink

    def sidecar_disappears(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if Path(path).name == "._example":
            raise FileNotFoundError(errno.ENOENT, "sidecar was removed with its file", path)

    monkeypatch.setattr(os, "unlink", sidecar_disappears)
    with project_update(tmp_path, (record,)):
        journal = tmp_path / ".cloudet-update"
        (journal / "example").write_bytes(b"")
        (journal / "._example").write_bytes(b"")
        write_atomic(record, lambda handle: handle.write(b"after"))

    assert record.read_bytes() == b"after"
    assert not list(tmp_path.glob(".cloudet-update*"))


def test_reopens_after_a_stopped_update(tmp_path):
    scans = leave_interrupted_update(tmp_path)
    recover_project_update(tmp_path)
    assert scans.read_bytes() == b"prior scans"


def test_reader_refuses_interrupted_update(tmp_path):
    """Reader refuses an interrupted update."""
    leave_interrupted_update(tmp_path)
    with pytest.raises(InterruptedProjectUpdate, match="interrupted"):
        with project_reader(tmp_path):
            pytest.fail("opened incomplete records")


@pytest.mark.parametrize(("field", "value"), [
    pytest.param("complete", "false", id="string-complete"),
    pytest.param("complete", 0, id="zero-complete"),
    pytest.param("complete", 1, id="one-complete"),
    pytest.param("complete", None, id="null-complete"),
    pytest.param("complete", ..., id="missing-complete"),
    pytest.param("records", [], id="non-mapping-records"),
    pytest.param("records", {"scans.json": 0}, id="invalid-backup-name"),
    pytest.param("versions", {}, id="missing-record-version"),
    pytest.param("versions", {"scans.json": []}, id="empty-record-versions"),
    pytest.param("versions", {"scans.json": ["z" * 64]}, id="invalid-version-digest"),
    pytest.param("versions", {"scans.json": [None]}, id="backup-without-original-digest"),
])
def test_invalid_update_manifest_keeps_files_at_both_entry_points(tmp_path, field, value):
    scans = leave_interrupted_update(tmp_path)
    journal = tmp_path / PROJECT_UPDATE_DIR
    manifest_path = journal / PROJECT_UPDATE_MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    if field != "complete":
        manifest["complete"] = True
    if value is ...:
        manifest.pop(field)
    else:
        manifest[field] = value
    manifest_path.write_text(json.dumps(manifest))
    paths = (scans, journal / "0", manifest_path)
    before = tuple(path.read_bytes() for path in paths)

    with pytest.raises(InterruptedProjectUpdate, match="pending project update cannot be read"):
        with project_reader(tmp_path):
            pytest.fail("Reader opened a malformed update.")
    with pytest.raises(InterruptedProjectUpdate, match="pending project update cannot be read"):
        recover_project_update(tmp_path)
    with pytest.raises(InterruptedProjectUpdate, match="pending project update cannot be read"):
        with project_update(tmp_path, (scans,)):
            pytest.fail("Writer started a publication over a malformed update.")

    assert tuple(path.read_bytes() for path in paths) == before


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("moves", [[], [["origin", "destination", "0" * 64]]], ids=["empty", "folder"])
def test_legacy_move_journal_preserves_records_and_folders(tmp_path, complete, moves):
    scans = leave_interrupted_update(tmp_path)
    journal = tmp_path / PROJECT_UPDATE_DIR
    manifest_path = journal / PROJECT_UPDATE_MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    manifest_path.write_text(json.dumps({**manifest, "complete": complete, "moves": moves}))
    origin, destination = tmp_path / "origin", tmp_path / "destination"
    origin.mkdir()
    destination.mkdir()
    original = origin / "points.txt"
    original.write_bytes(b"original location")
    moved = destination / "points.txt"
    moved.write_bytes(b"destination contents")
    paths = (scans, journal / "0", manifest_path, original, moved)
    before = tuple(path.read_bytes() for path in paths)

    with pytest.raises(InterruptedProjectUpdate, match="pending project update cannot be read"):
        with project_reader(tmp_path):
            pytest.fail("Reader opened a previous format.")
    with pytest.raises(InterruptedProjectUpdate, match="pending project update cannot be read"):
        recover_project_update(tmp_path)

    assert tuple(path.read_bytes() for path in paths) == before


@pytest.mark.parametrize("complete", [False, True])
def test_update_recovers_creation_and_deletion_together(tmp_path, monkeypatch, complete):
    deleted, created = tmp_path / "old.json", tmp_path / "new.json"
    deleted.write_bytes(b"old record")
    with monkeypatch.context() as patch:
        patch.setattr(updates, "_finish", lambda _journal: None)
        with project_update(tmp_path, (deleted, created)):
            remove_file(deleted)
            write_atomic(created, lambda handle: handle.write(b"new record"))
    journal = tmp_path / PROJECT_UPDATE_DIR
    manifest_path = journal / PROJECT_UPDATE_MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["complete"] is True
    if complete:
        with project_reader(tmp_path):
            assert not deleted.exists()
            assert created.read_bytes() == b"new record"
    else:
        manifest_path.write_text(json.dumps({**manifest, "complete": False}))
        with pytest.raises(InterruptedProjectUpdate, match="interrupted"):
            with project_reader(tmp_path):
                pytest.fail("Reader opened an unfinished update.")

    recover_project_update(tmp_path)

    if complete:
        assert not deleted.exists()
        assert created.read_bytes() == b"new record"
    else:
        assert deleted.read_bytes() == b"old record"
        assert not created.exists()
    assert not journal.exists()


def test_recovery_can_resume_after_a_backup_was_restored(tmp_path, monkeypatch):
    scans = leave_interrupted_update(tmp_path)
    copied = updates.copy_atomic

    def interrupt_after_copy(source, target):
        copied(source, target)
        raise OSError("interrupted while restoring")

    with monkeypatch.context() as patch:
        patch.setattr(updates, "copy_atomic", interrupt_after_copy)
        with pytest.raises(OSError, match="interrupted while restoring"):
            recover_project_update(tmp_path)
    assert scans.read_bytes() == b"prior scans"
    assert (tmp_path / PROJECT_UPDATE_DIR).is_dir()

    recover_project_update(tmp_path)

    assert scans.read_bytes() == b"prior scans"
    assert not (tmp_path / PROJECT_UPDATE_DIR).exists()


def test_recovery_keeps_an_unrelated_write(tmp_path):
    scans = leave_interrupted_update(tmp_path)
    scans.write_bytes(b"somebody else's data")
    with pytest.raises(InterruptedProjectUpdate, match="Nothing was restored"):
        recover_project_update(tmp_path)
    assert scans.read_bytes() == b"somebody else's data"


def test_open_window_blocks_cli_write(tmp_path, capsys):
    """Cli cannot write while a window is editable."""
    presence = ProjectPresence()
    presence.open(tmp_path, lambda text: pytest.fail(text))
    try:
        assert main(["register", str(tmp_path), "--restore-previous"]) == 1
    finally:
        presence.close()
    assert "open for editing" in capsys.readouterr().err


def test_cli_writer_forces_read_only_window(tmp_path):
    """Window opens read only during a cli write."""
    warnings = []
    presence = ProjectPresence()
    with project_cli_writer(tmp_path):
        presence.open(tmp_path, warnings.append)
        assert presence.read_only
        presence.close()
    assert len(warnings) == 1



def test_export_protects_other_open_project(tmp_path, capsys):
    """Export cannot write into another open project."""
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    save_scans(destination, ScanSet())
    presence = ProjectPresence()
    presence.open(destination, lambda text: pytest.fail(text))
    try:
        assert main(["measure", "export", str(source), str(destination / "dimensions.json")]) == 1
    finally:
        presence.close()
    assert "open for editing" in capsys.readouterr().err
