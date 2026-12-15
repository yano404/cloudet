"""Check project records against the versions last seen by the editor."""

from contextlib import contextmanager
from threading import Lock

from cloudet.data.files import FileVersion, InterruptedProjectUpdate, track_publications


class EditVersions:
    """Distinguish an editor's own publications from changes made elsewhere."""

    def __init__(self, paths):
        self.paths = tuple(paths)
        self._lock = Lock()
        self._versions = self._record_versions(self.paths)

    def _record_versions(self, paths):
        return {path: (path.resolve(), FileVersion.at_path(path)) for path in paths}

    def require_unchanged_records(self):
        """Refuse restoration against independently changed project records."""
        with self._lock:
            for path, version in self._record_versions(self.paths).items():
                if self._versions[path] != version:
                    raise InterruptedProjectUpdate(f"{path.name} changed outside this window.")

    @contextmanager
    def observe(self):
        """Adopt publications made by this action, including related records."""
        by_path = {path.resolve(): path for path in self.paths}
        written = set()

        def published(_source, target):
            if path := by_path.get(target.resolve()):
                written.add(path)

        try:
            with track_publications(published):
                yield
        finally:
            with self._lock:
                self._versions.update(self._record_versions(written))
