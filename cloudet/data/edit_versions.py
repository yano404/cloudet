"""Check project records against the versions last seen by the editor."""

from contextlib import contextmanager
from threading import Lock

from cloudet.data.files import FileVersion, InterruptedProjectUpdate, track_publications


class EditVersions:
    """Distinguish an editor's own publications from changes made elsewhere."""

    def __init__(self, paths, *, related_records, is_related_record):
        self.paths = tuple(paths)
        self._fixed = frozenset(self.paths)
        self._related_records = related_records
        self._is_related_record = is_related_record
        self._lock = Lock()
        self._versions = self._record_versions((*self.paths, *related_records()))

    def _record_versions(self, paths):
        return {path: (path.resolve(), FileVersion.at_path(path)) for path in paths}

    def require_unchanged_records(self, *, include_related=True):
        """Refuse restoration against independently changed project records."""
        with self._lock:
            paths = self._versions.keys() | set(self._related_records()) if include_related else self.paths
            for path, version in self._record_versions(paths).items():
                if self._versions.get(path) != version:
                    raise InterruptedProjectUpdate(f"{path.name} changed outside this window.")

    @contextmanager
    def observe(self):
        """Adopt publications made by this action, including related records."""
        by_path = {path.resolve(): path for path in self.paths}
        written = set()

        def published(source, target):
            if path := by_path.get(target.resolve()):
                written.add(path)
            written.update(path for path in (source, target)
                           if path is not None and self._is_related_record(path))

        try:
            with track_publications(published):
                yield
        finally:
            with self._lock:
                for path, version in self._record_versions(written).items():
                    if path in self._fixed or version[1] is not None:
                        self._versions[path] = version
                    else:
                        self._versions.pop(path, None)
