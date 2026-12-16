"""Identify the resolved point files used by a survey action."""

from dataclasses import asdict, dataclass
from pathlib import Path

from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import CloudSource, capture_cloud_source, prepare_cloud_identity
from cloudet.data.files import capture_reads, json_digest
from cloudet.data.pose_files import active_adjustment_id, lone_scan
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.data.survey.measurement_errors import InvalidMeasurement


POINT_CONTENT_RECEIPT = "content"


def point_file_receipt(root, sources):
    """Record the scans and the content fingerprint of the points they supplied."""
    return {"scan_input_version": point_content_version(root, sources),
            "scan_version_kind": POINT_CONTENT_RECEIPT,
            "placed_scans": [source.scan for source in sources]}


@dataclass(frozen=True)
class PointFile(CloudSource):
    """An adjustment's captured point file with its scan label."""

    scan: str

    def require_same_point_version(self, action):
        """Refuse to publish numbers read from a different source file."""
        if not self.matches_point_file():
            raise InvalidMeasurement(f"{self.scan}: scan points changed during {action}; its result was not saved.")


def capture_point_files(root, scans, placed):
    """Resolve each enabled, placed scan once without reading point data."""
    sources = []
    for scan in scans:
        if scan.enabled and scan.id in placed:
            source = capture_cloud_source(resolve_cloud_path(root, scan))
            sources.append(PointFile(source.selected, source.path, source.version, scan.id))
    return tuple(sources)


def point_files_version(sources, *, project=None):
    """Fingerprint point files, using project-relative paths when requested."""
    root = Path(project).resolve() if project is not None else None
    entries = []
    for source in sources:
        path = source.path.relative_to(root) if root is not None and source.path.is_relative_to(root) else source.path
        entries.append((source.scan, str(path), asdict(source.version) if source.version else None))
    return json_digest(entries)


def point_content_version(root, sources, *, cancelled=None, remember=False, require_readable=False):
    """Identify each scan's point data independently of its path and file metadata."""
    identities = []
    for source in sources:
        if cancelled is not None and cancelled():
            raise InterruptedError("Point cloud verification was stopped")
        if source.version is None and require_readable:
            raise InvalidMeasurement(f"{source.scan}: the point file cannot be read for conversion.")
        identity = None
        if source.version is not None:
            memo = scan_cache_dir(root, source.scan)
            with capture_reads(isolated=True):
                try:
                    prepared = prepare_cloud_identity(source.path, memo_dir=memo, should_stop=cancelled)
                except InterruptedError:
                    raise
                except OSError:
                    if require_readable:
                        raise
                    # An unreadable scan is a measured input state.
                    source.require_same_point_version("point cloud verification")
                else:
                    source.require_same_point_version("point cloud verification")
                    if remember:
                        prepared.remember()
                    identity = prepared.identity
        identities.append((source.scan, identity))
    return json_digest(identities)


def placed_point_inputs(root):
    """Record every point file that can contribute when replaying a catalogue action."""
    registration = load_registration(root)
    scans = load_scans(root)
    adjustment = active_adjustment_id(root, registration, scans)
    if adjustment is None:
        return {}
    versions = {"adjustment": adjustment}
    if scans is not None:
        placed = registration["transforms"] if registration is not None else (lone_scan(root, scans),)
        files = capture_point_files(root, scans, placed)
        versions["survey_inputs"] = [point_file_receipt(root, files)]
    return versions
