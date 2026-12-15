"""An advisory record of the processes that have a project open."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from socket import gethostname
from uuid import uuid4

from cloudet.data.project_updates import recover_project_update
from cloudet.data.files import FileLock
from cloudet.data.osfiles import glob_files
from cloudet.data.formats import PRESENCE, load_payload
from cloudet.data.records import record_document

__all__ = ["PROJECT_ALREADY_OPEN", "ProjectPresence"]

PROJECT_ALREADY_OPEN = (
    "This project is open in another window. Opened read-only."
)


class ProjectPresence:
    """Track one window's open project and its exclusive edit rights."""

    def __init__(self):
        self.root = None
        self._record = None
        self._editor = None
        self.read_only = False

    def open(self, project, warn):
        """Claim the editor lock or open read-only and report the conflict."""
        root = Path(project).resolve()
        if root == self.root:
            return
        self.close()
        self.root = root
        machine, process_id = gethostname(), os.getpid()
        editor = _editor_lock(root)
        try:
            lock_acquired = root.is_dir() and editor.acquire(wait=False)
        except OSError:
            lock_acquired = False
        if not lock_acquired:
            self.read_only = True
            warn(PROJECT_ALREADY_OPEN)
            return
        self._editor = editor
        record = root / f".cloudet-open-{uuid4().hex}.json"
        temporary = record.with_suffix(".tmp")
        try:
            payload = {"pid": process_id, "machine": machine, "opened_at": datetime.now(timezone.utc).isoformat()}
            temporary.write_text(json.dumps(record_document(PRESENCE, payload)), encoding="utf-8")
            temporary.replace(record)
            self._record = record
        except OSError:
            _remove(temporary)

        open_elsewhere = False
        for entry in glob_files(root, ".cloudet-open-*.json"):
            try:
                presence = load_payload(entry, PRESENCE)
                other_machine, other_process_id = presence["machine"], presence["pid"]
                if not isinstance(other_machine, str) or type(other_process_id) is not int or other_process_id <= 0:
                    continue
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if other_machine != machine:
                open_elsewhere = True
            elif other_process_id != process_id:
                try:
                    os.kill(other_process_id, 0)
                except (ProcessLookupError, OverflowError):
                    _remove(entry)
                except PermissionError:
                    open_elsewhere = True  # the process exists under another user
                else:
                    open_elsewhere = True
        if open_elsewhere:
            self._editor.release()
            self._editor = None
            self.read_only = True
            warn(PROJECT_ALREADY_OPEN)

    def close(self):
        """Remove this window's presence record and release its editor lock."""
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


def _editor_lock(root: Path) -> FileLock:
    return FileLock(root if os.name != "nt" else root / ".cloudet-editor.lock", directory=os.name != "nt")


@contextmanager
def project_cli_writer(project: str | Path, *, enabled: bool = True):
    """Take the same exclusive edit rights as a window for a CLI write."""
    if not enabled:
        yield
        return
    root = Path(project).resolve()
    editor = _editor_lock(root)
    if not editor.acquire(wait=False):
        raise ValueError("This project is open for editing in another window or command.")
    try:
        recover_project_update(root)
        yield
    finally:
        editor.release()
