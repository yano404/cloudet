"""Editing rights and recovery across project records."""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cloudet.cli import main
from cloudet.data.files import InterruptedProjectUpdate, project_reader, write_atomic
from cloudet.data.presence import ProjectPresence, project_cli_writer
from cloudet.data.project_updates import capture_project_edit, project_update, recover_project_update
from cloudet.data.scans import ScanSet, save_scans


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


def stop_update(tmp_path):
    scans = tmp_path / "scans.json"
    scans.write_bytes(b"prior scans")
    writer = """
from pathlib import Path
from cloudet.data.files import write_atomic
from cloudet.data.project_updates import project_update
import os, sys
root = Path(sys.argv[1])
scans = root / "scans.json"
with project_update(root, (scans,)):
    write_atomic(scans, lambda handle: handle.write(b"new scans"))
    os._exit(23)
"""
    result = subprocess.run([sys.executable, "-B", "-c", writer, str(tmp_path)], check=False)
    assert result.returncode == 23
    return scans


def test_reopens_after_a_stopped_update(tmp_path):
    scans = stop_update(tmp_path)
    recover_project_update(tmp_path)
    assert scans.read_bytes() == b"prior scans"


def test_reader_refuses_interrupted_update(tmp_path):
    """Reader refuses an interrupted update."""
    stop_update(tmp_path)
    with pytest.raises(InterruptedProjectUpdate, match="interrupted"):
        with project_reader(tmp_path):
            pytest.fail("opened incomplete records")


def test_recovery_keeps_an_unrelated_write(tmp_path):
    scans = stop_update(tmp_path)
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


@pytest.mark.rendering
def test_read_only_reports_incomplete_update(qtbot, tmp_path, monkeypatch):
    """Read only window reports the interrupted update."""
    # The other tests in this module exercise records without opening a window.
    from PySide6.QtWidgets import QApplication

    from cloudet.gui.project_files import ProjectFiles
    from cloudet.gui.window import ProjectWindow

    stop_update(tmp_path)
    app = QApplication.instance() or QApplication([])
    presence = ProjectPresence()
    presence.open(tmp_path, lambda text: pytest.fail(text))
    monkeypatch.setattr(ProjectFiles, "_warn_project_open", lambda *_: None)
    window = ProjectWindow(tmp_path)
    try:
        assert "A project update was interrupted" in window.statusBar().currentMessage()
        assert window.project_state.view.root is None
    finally:
        window.close()
        presence.close()
        qtbot.waitUntil(lambda: window.closed)
