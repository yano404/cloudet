"""Editing rights and recovery across project records."""

from pathlib import Path
import subprocess
import sys

import pytest

from cloudet.cli import main
from cloudet.data.presence import ProjectPresence, project_cli_writer
from cloudet.data.project_updates import project_update, recover_project_update


def test_rollback_restores_the_prior_records(tmp_path):
    scans = tmp_path / "scans.json"
    markers = tmp_path / "markers.json"
    scans.write_bytes(b"prior scans")
    with pytest.raises(OSError, match="interrupted"):
        with project_update(tmp_path, (scans, markers)):
            scans.write_bytes(b"new scans")
            markers.write_bytes(b"new markers")
            raise OSError("interrupted")
    assert (scans.read_bytes(), markers.exists()) == (b"prior scans", False)


def test_reopens_after_a_stopped_update(tmp_path):
    scans = tmp_path / "scans.json"
    scans.write_bytes(b"prior scans")
    writer = """
from pathlib import Path
from cloudet.data.project_updates import project_update
import os, sys
root = Path(sys.argv[1])
scans = root / "scans.json"
with project_update(root, (scans,)):
    scans.write_bytes(b"new scans")
    os._exit(23)
"""
    result = subprocess.run([sys.executable, "-B", "-c", writer, str(tmp_path)], check=False)
    assert result.returncode == 23
    recover_project_update(tmp_path)
    assert scans.read_bytes() == b"prior scans"


def test_cli_cannot_write_while_a_window_is_editable(tmp_path, capsys):
    presence = ProjectPresence()
    presence.open(tmp_path, lambda text: pytest.fail(text))
    try:
        assert main(["register", str(tmp_path), "--restore-previous"]) == 1
    finally:
        presence.close()
    assert "open for editing" in capsys.readouterr().err


def test_window_opens_read_only_during_a_cli_write(tmp_path):
    warnings = []
    presence = ProjectPresence()
    with project_cli_writer(tmp_path):
        presence.open(tmp_path, warnings.append)
        assert presence.read_only
        presence.close()
    assert len(warnings) == 1
