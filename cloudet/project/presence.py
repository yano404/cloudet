"""An advisory record of the processes that have a project open."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from socket import gethostname
from uuid import uuid4

from cloudet.project.osfiles import glob_files

__all__ = ["PROJECT_ALREADY_OPEN", "ProjectPresence"]

PROJECT_ALREADY_OPEN = (
    "このプロジェクトは別の窓でも開かれています。両方で保存すると、先に保存した変更が消えることがあります。"
)


class ProjectPresence:
    def __init__(self):
        self.root = None
        self._record = None

    def open(self, project, warn):
        root = Path(project).resolve()
        if root == self.root:
            return
        self.close()
        self.root = root
        machine, pid = gethostname(), os.getpid()
        record = root / f".cloudet-open-{uuid4().hex}.json"
        temporary = record.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps({"pid": pid, "machine": machine,
                                             "opened_at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
            temporary.replace(record)
            self._record = record
        except OSError:
            _remove(temporary)

        other = False
        for entry in glob_files(root, ".cloudet-open-*.json"):
            try:
                doc = json.loads(entry.read_text(encoding="utf-8"))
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
            warn(PROJECT_ALREADY_OPEN)

    def close(self):
        if self._record is not None:
            _remove(self._record)
            self._record = None
        self.root = None


def _remove(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # presence is advisory, including on a read-only project
