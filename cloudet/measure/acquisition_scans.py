"""Capture the point files that give acquired vertex numbers their meaning."""

from dataclasses import asdict, dataclass
from pathlib import Path

from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import prepare_cloud_identity
from cloudet.data.files import FileVersion, capture_reads, json_digest
from cloudet.data.scans import resolve_cloud_path
from cloudet.measure.measurement_errors import InvalidMeasurement


def _point_file_stamp(path):
    try:
        return FileVersion.from_stat(path.stat())
    except OSError:
        return None


def _point_file_scope(sources):
    return json_digest([(source.scan, str(source.path), asdict(source.version) if source.version else None)
                        for source in sources])


@dataclass(frozen=True)
class _ScanSource:
    scan: str
    selected: Path
    path: Path
    version: FileVersion | None

    def verify_file_version(self, action):
        if self.selected.resolve() != self.path or _point_file_stamp(self.path) != self.version:
            raise InvalidMeasurement(f"{self.scan}: scan points changed during {action}; its result was not saved.")


@dataclass(frozen=True)
class AcquisitionScans:
    """Resolved scan paths and the file versions from one placement."""

    sources: tuple[_ScanSource, ...]
    stat_token: str

    @classmethod
    def capture_placed_files(cls, root, scans, placed):
        """Resolve each enabled, placed scan once without reading point data."""
        sources = []
        for scan in scans:
            if scan.enabled and scan.id in placed:
                selected = resolve_cloud_path(root, scan)
                path = selected.resolve()
                sources.append(_ScanSource(scan.id, selected, path, _point_file_stamp(path)))
        return cls(tuple(sources), _point_file_scope(sources))

    def only_fit_sources(self, scan_ids):
        """Keep only the point files that can contribute to the fitted faces."""
        selected = tuple(source for source in self.sources if source.scan in scan_ids)
        return AcquisitionScans(selected, _point_file_scope(selected))

    @property
    def cloud_paths(self):
        """Use the captured paths for the search itself."""
        return {source.scan: source.path for source in self.sources}

    def cloud_content_version(self, root, *, cancelled=None, remember=False):
        """Identify each scan's point data independently of its path and file metadata."""
        identities = []
        for source in self.sources:
            if cancelled is not None and cancelled():
                raise InterruptedError("Point cloud verification was stopped")
            identity = None
            if source.version is not None:
                memo = scan_cache_dir(root, source.scan)
                with capture_reads(isolated=True):
                    try:
                        prepared = prepare_cloud_identity(source.path, memo_dir=memo, should_stop=cancelled)
                    except InterruptedError:
                        raise
                    except OSError:
                        # A missing or unreadable scan is a measured input state.
                        source.verify_file_version("point cloud verification")
                    else:
                        source.verify_file_version("point cloud verification")
                        if remember:
                            prepared.remember()
                        identity = prepared.identity
            identities.append((source.scan, identity))
        return json_digest(identities)

    def verify_cloud_versions(self, action="Find"):
        """Refuse to publish numbers read from a different source file."""
        for source in self.sources:
            source.verify_file_version(action)
