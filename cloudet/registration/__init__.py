"""Registration of several scans into one frame.

Inputs: ``scans.json`` (the point clouds) and ``registration/markers.json``
(marker observations). Output (later): ``registration/transforms.json``.
"""

from cloudet.registration.checks import (
    Issue,
    MarkerLink,
    check_markers,
    check_scans,
    has_errors,
    marker_links,
)
from cloudet.registration.markers import (
    MarkerSet,
    Observation,
    load_markers,
    markers_path,
    parse_markers_text,
    read_markers_csv,
    save_markers,
)
from cloudet.registration.scans import (
    Scan,
    ScanSet,
    is_valid_scan_id,
    load_scans,
    resolve_cloud_path,
    save_scans,
    scan_set_from_files,
    scans_path,
)

__all__ = [
    "Issue",
    "MarkerLink",
    "MarkerSet",
    "Observation",
    "Scan",
    "ScanSet",
    "check_markers",
    "check_scans",
    "has_errors",
    "is_valid_scan_id",
    "load_markers",
    "load_scans",
    "marker_links",
    "markers_path",
    "parse_markers_text",
    "read_markers_csv",
    "resolve_cloud_path",
    "save_markers",
    "save_scans",
    "scan_set_from_files",
    "scans_path",
]
