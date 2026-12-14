"""Identify the resolved point files used by a survey action."""

from dataclasses import asdict, dataclass
from pathlib import Path

from cloudet.data.files import FileVersion, json_digest
from cloudet.data.pose_files import active_adjustment_id, lone_scan
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import load_scans, resolve_cloud_path


@dataclass(frozen=True)
class PointFile:
    """The selected and resolved paths and metadata of one scan's points."""

    scan: str
    selected: Path
    path: Path
    version: FileVersion | None

    def matches_point_file(self):
        """Check the selected link and file metadata without opening the cloud."""
        return self.selected.resolve() == self.path and FileVersion.at_path(self.path) == self.version


def capture_point_files(root, scans, placed):
    """Resolve each enabled, placed scan once without reading point data."""
    sources = []
    for scan in scans:
        if scan.enabled and scan.id in placed:
            selected = resolve_cloud_path(root, scan)
            path = selected.resolve()
            sources.append(PointFile(scan.id, selected, path, FileVersion.at_path(path)))
    return tuple(sources)


def point_files_version(sources):
    """Fingerprint which paths and file versions were read."""
    return json_digest([(source.scan, str(source.path), asdict(source.version) if source.version else None)
                        for source in sources])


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
        versions["survey_inputs"] = [{"scan_input_version": point_files_version(files), "scan_version_kind": "file",
                                      "placed_scans": [source.scan for source in files]}]
    return versions
