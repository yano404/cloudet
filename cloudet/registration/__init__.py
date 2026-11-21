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
from cloudet.registration.propagate import (
    GapResult,
    MergedPlane,
    PlaneObservation,
    PoseCovariance,
    RegisteredPlane,
    load_pose_covariance,
    merge_planes,
    plane_fit_variance,
    plane_pair_gap,
    register_plane,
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
    "GapResult",
    "IcpResult",
    "Issue",
    "MarkerLink",
    "MarkerSet",
    "MergedPlane",
    "Observation",
    "PairEdge",
    "PlaneObservation",
    "PoseCovariance",
    "RegisteredPlane",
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
    "load_pose_covariance",
    "load_scans",
    "marker_links",
    "markers_path",
    "merge_planes",
    "merge_stickers",
    "select_features",
    "pair_icp",
    "parse_markers_text",
    "plane_fit_variance",
    "plane_pair_gap",
    "point_to_plane_information",
    "read_markers_csv",
    "register_plane",
    "resolve_cloud_path",
    "save_markers",
    "save_scans",
    "scan_set_from_files",
    "scans_path",
    "sticker_observations",
]
