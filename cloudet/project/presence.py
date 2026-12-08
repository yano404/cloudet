"""An advisory record of the processes that have a project open."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from socket import gethostname
from uuid import uuid4

from cloudet.project.files import FileLock
from cloudet.project.osfiles import glob_files
from cloudet.project.formats import PRESENCE, load_payload
from cloudet.project.records import record_document

__all__ = ["PROJECT_ALREADY_OPEN", "ProjectPresence"]

PROJECT_ALREADY_OPEN = (
    "このプロジェクトは別の窓で編集中です。読み取り専用で開きました。"
)


class ProjectPresence:
    def __init__(self):
        self.root = None
        self._record = None
        self._editor = None
        self.read_only = False

    def open(self, project, warn):
        root = Path(project).resolve()
        if root == self.root:
            return
        self.close()
        self.root = root
        machine, pid = gethostname(), os.getpid()
        editor = FileLock(root if os.name != "nt" else root / ".cloudet-editor.lock", directory=os.name != "nt")
        try:
            locked = root.is_dir() and editor.acquire(wait=False)
        except OSError:
            locked = False
        if not locked:
            self.read_only = True
            warn(PROJECT_ALREADY_OPEN)
            return
        self._editor = editor
        record = root / f".cloudet-open-{uuid4().hex}.json"
        temporary = record.with_suffix(".tmp")
        try:
            payload = {"pid": pid, "machine": machine, "opened_at": datetime.now(timezone.utc).isoformat()}
            temporary.write_text(json.dumps(record_document(PRESENCE, payload)), encoding="utf-8")
            temporary.replace(record)
            self._record = record
        except OSError:
            _remove(temporary)

        other = False
        for entry in glob_files(root, ".cloudet-open-*.json"):
            try:
                doc = load_payload(entry, PRESENCE)
                other_machine, other_pid = doc["machine"], doc["pid"]
                if not isinstance(other_machine, str) or type(other_pid) is not int or other_pid <= 0:
                    continue
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if other_machine != machine:
                other = True
            elif other_pid != pid:
                try:
                    os.kill(other_pid, 0)
                except (ProcessLookupError, OverflowError):
                    _remove(entry)
                except PermissionError:
                    other = True  # the process exists under another user
                else:
                    other = True
        if other:
            self._editor.release()
            self._editor = None
            self.read_only = True
            warn(PROJECT_ALREADY_OPEN)

    def close(self):
        if self._record is not None:
            _remove(self._record)
            self._record = None
        if self._editor is not None:
            self._editor.release()
            self._editor = None
        self.read_only = False
        self.root = None


def _remove(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # presence is advisory, including on a read-only project
