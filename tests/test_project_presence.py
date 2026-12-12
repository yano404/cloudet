from datetime import datetime
import json
import os
from socket import gethostname

import pytest

from cloudet.data.presence import PROJECT_ALREADY_OPEN, ProjectPresence
from support import read_project_json


@pytest.fixture
def project_open_elsewhere(tmp_path):
    first = tmp_path / ".cloudet-open-first.json"
    second = tmp_path / ".cloudet-open-second.json"
    first.write_text(json.dumps({"pid": os.getppid(), "machine": gethostname()}))
    second.write_text(json.dumps({"pid": 123, "machine": "other-host"}))
    warnings = []
    presence = ProjectPresence()
    presence.open(tmp_path, warnings.append)
    presence.open(tmp_path, warnings.append)
    try:
        yield presence, {first, second}, warnings
    finally:
        presence.close()


def test_opening_twice_warns_about_other_processes_once(project_open_elsewhere):
    _, _, warnings = project_open_elsewhere
    assert warnings == [PROJECT_ALREADY_OPEN]


def test_presence_record_describes_this_process(tmp_path, project_open_elsewhere):
    _, existing, _ = project_open_elsewhere
    own, = set(tmp_path.glob(".cloudet-open-*.json")) - existing
    record = read_project_json(own)
    assert record["pid"] == os.getpid() and record["machine"] == gethostname()
    assert datetime.fromisoformat(record["opened_at"]).tzinfo is not None


def test_closing_only_removes_this_processs_record(tmp_path, project_open_elsewhere):
    presence, existing, _ = project_open_elsewhere
    presence.close()
    assert set(tmp_path.glob(".cloudet-open-*.json")) == existing


def test_stale_local_process_is_replaced_without_a_warning(tmp_path, monkeypatch):
    stale = tmp_path / ".cloudet-open-stale.json"
    stale.write_text(json.dumps({"pid": 123, "machine": gethostname()}))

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
