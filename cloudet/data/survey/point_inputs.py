"""Identify the resolved point files used by a survey action."""

from dataclasses import asdict, dataclass
from pathlib import Path

from cloudet.data.cloud_identity import CloudSource, capture_cloud_source
from cloudet.data.files import json_digest
from cloudet.data.pose_files import active_adjustment_id, lone_scan
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import load_scans, resolve_cloud_path


PROJECT_POINT_FILE_VERSION = "project-files"

@dataclass(frozen=True)
class PointFile(CloudSource):
    """An adjustment's captured point file with its scan label."""

    scan: str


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
        versions["survey_inputs"] = [{"scan_input_version": point_files_version(files, project=root),
                                      "scan_version_kind": PROJECT_POINT_FILE_VERSION,
                                      "placed_scans": [source.scan for source in files]}]
    return versions
