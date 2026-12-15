"""Capture the point files that give acquired vertex numbers their meaning."""

from dataclasses import dataclass

from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import prepare_cloud_identity
from cloudet.data.files import capture_reads, json_digest
from cloudet.data.survey.point_inputs import PointFile, capture_point_files, point_files_version
from cloudet.data.survey.measurement_errors import InvalidMeasurement


def _require_current(source, action):
    if not source.matches_point_file():
        raise InvalidMeasurement(f"{source.scan}: scan points changed during {action}; its result was not saved.")


@dataclass(frozen=True)
class AcquisitionScans:
    """Resolved scan paths and the file versions from one placement."""

    sources: tuple[PointFile, ...]
    stat_token: str

    @classmethod
    def capture_placed_files(cls, root, scans, placed):
        """Resolve each enabled, placed scan once without reading point data."""
        sources = capture_point_files(root, scans, placed)
        return cls(sources, point_files_version(sources))

    def only_fit_sources(self, scan_ids):
        """Keep only the point files that can contribute to the fitted faces."""
        selected = tuple(source for source in self.sources if source.scan in scan_ids)
        return AcquisitionScans(selected, point_files_version(selected))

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
                        _require_current(source, "point cloud verification")
                    else:
                        _require_current(source, "point cloud verification")
                        if remember:
                            prepared.remember()
                        identity = prepared.identity
            identities.append((source.scan, identity))
        return json_digest(identities)

    def verify_cloud_versions(self, action="Find"):
        """Refuse to publish numbers read from a different source file."""
        for source in self.sources:
            _require_current(source, action)
