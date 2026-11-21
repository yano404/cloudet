"""Registration of several scans into one frame.

Inputs: ``scans.json`` (the point clouds) and ``registration/markers.json``
(marker observations). Output: ``registration/transforms.json``.
:func:`adjust` solves the per-scan corrections from markers and ICP edges;
:func:`pair_icp` (needs Open3D) produces those edges;
:mod:`cloudet.registration.run` runs both over a project.
"""

from cloudet.registration.adjust import (
    Adjustment,
    PairEdge,
    adjust,
    point_to_plane_information,
)
from cloudet.registration.checks import (
    Issue,
    MarkerLink,
    check_markers,
    check_scans,
    has_errors,
    marker_links,
)
from cloudet.registration.icp import IcpResult, pair_icp
from cloudet.registration.markers import (
    MarkerSet,
    Observation,
    load_markers,
    markers_path,
    parse_markers_text,
    read_markers_csv,
    save_markers,
)
from cloudet.registration.stickers import (
    StickerCircle,
    StickerMerge,
    merge_stickers,
    select_features,
    sticker_observations,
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
    "Adjustment",
    "IcpResult",
    "Issue",
    "MarkerLink",
    "MarkerSet",
    "Observation",
    "PairEdge",
    "Scan",
    "ScanSet",
    "StickerCircle",
    "StickerMerge",
    "adjust",
    "check_markers",
    "check_scans",
    "has_errors",
    "is_valid_scan_id",
    "load_markers",
    "load_scans",
    "marker_links",
    "markers_path",
    "merge_stickers",
    "select_features",
    "pair_icp",
    "parse_markers_text",
    "point_to_plane_information",
    "read_markers_csv",
    "resolve_cloud_path",
    "save_markers",
    "save_scans",
    "scan_set_from_files",
    "scans_path",
    "sticker_observations",
]
