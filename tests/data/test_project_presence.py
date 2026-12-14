from datetime import datetime
import os
from socket import gethostname

import pytest

from cloudet.data.presence import PROJECT_ALREADY_OPEN, ProjectPresence
from cloudet.data.formats import PRESENCE, store_payload
from tests.support.project_records import read_project_json


@pytest.fixture
def project_open_elsewhere(tmp_path):
    first = tmp_path / ".cloudet-open-first.json"
    second = tmp_path / ".cloudet-open-second.json"
    store_payload(first, PRESENCE, {"pid": os.getppid(), "machine": gethostname()})
    store_payload(second, PRESENCE, {"pid": 123, "machine": "other-host"})
    warnings = []
    presence = ProjectPresence()
    presence.open(tmp_path, warnings.append)
    presence.open(tmp_path, warnings.append)
    try:
        yield presence, {first, second}, warnings
    finally:
        presence.close()


def test_warns_about_other_processes_once(project_open_elsewhere):
    """Opening twice warns about other processes once."""
    _, _, warnings = project_open_elsewhere
    assert warnings == [PROJECT_ALREADY_OPEN]


def test_record_identifies_current_process(tmp_path, project_open_elsewhere):
    """Presence record describes this process."""
    _, existing, _ = project_open_elsewhere
    own, = set(tmp_path.glob(".cloudet-open-*.json")) - existing
    record = read_project_json(own)
    assert record["pid"] == os.getpid() and record["machine"] == gethostname()
    assert datetime.fromisoformat(record["opened_at"]).tzinfo is not None


def test_close_removes_only_own_record(tmp_path, project_open_elsewhere):
    """Closing only removes this processs record."""
    presence, existing, _ = project_open_elsewhere
    presence.close()
    assert set(tmp_path.glob(".cloudet-open-*.json")) == existing


def test_replaces_dead_local_process_quietly(tmp_path, monkeypatch):
    """Stale local process is replaced without a warning."""
    stale = tmp_path / ".cloudet-open-stale.json"
    store_payload(stale, PRESENCE, {"pid": 123, "machine": gethostname()})

    def probe(pid, signal):
        assert pid == 123 and signal == 0
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", probe)
    warnings = []
    presence = ProjectPresence()
    presence.open(tmp_path, warnings.append)
    assert warnings == [] and not stale.exists()
    assert len(list(tmp_path.glob(".cloudet-open-*.json"))) == 1
    presence.close()
    assert not list(tmp_path.glob(".cloudet-open-*.json"))
