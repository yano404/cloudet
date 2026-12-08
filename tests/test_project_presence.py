from datetime import datetime
import json
import os
from socket import gethostname

from cloudet.project.presence import PROJECT_ALREADY_OPEN, ProjectPresence
from support import read_project_json


def test_other_process_warns_once_and_close_only_removes_own_record(tmp_path):
    first = tmp_path / ".cloudet-open-first.json"
    second = tmp_path / ".cloudet-open-second.json"
    first.write_text(json.dumps({"pid": os.getppid(), "machine": gethostname()}))
    second.write_text(json.dumps({"pid": 123, "machine": "other-host"}))
    warnings = []
    presence = ProjectPresence()
    presence.open(tmp_path, warnings.append)
    presence.open(tmp_path, warnings.append)
    assert warnings == [PROJECT_ALREADY_OPEN]
    own, = set(tmp_path.glob(".cloudet-open-*.json")) - {first, second}
    doc = read_project_json(own)
    assert doc["pid"] == os.getpid() and doc["machine"] == gethostname()
    assert datetime.fromisoformat(doc["opened_at"]).tzinfo is not None
    presence.close()
    assert set(tmp_path.glob(".cloudet-open-*.json")) == {first, second}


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
