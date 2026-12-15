"""Which saved ICP edges and thinned clouds are still valid.

Overlap computation and its freshness check use the same rule for reusing pairs.
After a cancelled computation, the missing pairs still need to be computed.

A scan's cloud is known by its content (:mod:`cloudet.data.cloud_identity`),
its hash remembered in ``scans/<id>/cache``. Records written before
(absolute path, size, mtime) still match a cloud that has not moved or
changed since.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import check_ply, read_ply_xyz, validate_xyz
from cloudet.data.block_cache import build_blocks, load_blocks
from cloudet.data.cache_paths import registration_points_paths, scan_cache_dir
from cloudet.data.cloud_identity import cloud_identity, matches_cloud_identity, prepare_cloud_identity
from cloudet.data.files import FileVersion, project_reader, write_npy_atomic
from cloudet.data.input_versions import file_states_version
from cloudet.data.formats import load_cache, store_cache
from cloudet.data.project_updates import project_update
from cloudet.data.scans import Scan, resolve_cloud_path
from cloudet.data.overlap_files import overlap_generation_ready
from cloudet.data.operations.operation_results import operation_result_key

__all__ = ["ReusableEdges", "edge_key", "reusable_edges", "same_cloud", "scan_cloud_identity"]

# Increment when the calculation interprets the stored ICP conditions differently.
OVERLAP_CALCULATION_VERSION = 1
OVERLAP_POINTS_CHANGED = "The overlap point files changed. Choose the overlap again."


@dataclass(frozen=True)
class OverlapPointFiles:
    """The files that identify both sides' thinned points in one overlap."""

    source: tuple
    target: tuple

    @property
    def version(self):
        """Identify the file evidence shared by the overlap faces and residuals."""
        return file_states_version((*self.source, *self.target))


def overlap_point_files(root, scans, pair, voxel_mm):
    """Capture the original cloud, thinned point and identity files of each scan."""
    evidence = []
    for identity in pair:
        scan = scans.get(identity)
        paths = (resolve_cloud_path(root, scan), *registration_points_paths(root, identity, voxel_mm))
        evidence.append(tuple((path.resolve(), FileVersion.at_path(path)) for path in paths))
    return OverlapPointFiles(*evidence)


def edge_key(conditions):
    """Identify the ICP settings independently of their on-disk number spelling."""
    if not isinstance(conditions, dict):
        return None
    values = {name: _condition_value(value) for name, value in conditions.items()}
    return operation_result_key("register.overlaps.compute", values, {},
                                calculation_version=OVERLAP_CALCULATION_VERSION)


def _condition_value(value):
    if isinstance(value, bool) or (isinstance(value, float) and value.is_integer()):
        return int(value)
    return value


def scan_cloud_identity(root: Path, scan: Scan, *, write_memo: bool = True) -> dict:
    """The scan's cloud by content, the hash remembered in the scan's cache directory."""
    return cloud_identity(resolve_cloud_path(root, scan), memo_dir=scan_cache_dir(root, scan.id),
                          write_memo=write_memo)


def capture_overlap_cloud(root, scan):
    """Capture the portable digest and verify the source version that produced it."""
    source = prepare_cloud_identity(resolve_cloud_path(root, scan), memo_dir=scan_cache_dir(root, scan.id))
    verify_overlap_cloud(scan.id, source)
    source.remember()
    return source


def verify_overlap_cloud(scan, source):
    """Refuse to publish representative points for a file that changed during ICP."""
    try:
        if source.matches_source():
            return
    except FileNotFoundError:
        pass
    raise CalculationRefused(f"The point file for {scan} changed. Compute overlaps again.")


def same_cloud(recorded, fp: dict, root: Path, scan: Scan) -> bool:
    """``recorded`` (an index's or a thinned cloud's fingerprint) is the cloud ``fp`` describes."""
    return matches_cloud_identity(recorded, fp, resolve_cloud_path(root, scan))


def voxel_downsample(xyz: np.ndarray, voxel_mm: float) -> np.ndarray:
    """Average each voxel of a scan in double precision."""
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0 or voxel_mm <= 0:
        return points.copy()
    cells = np.floor((points - points.min(axis=0)) / voxel_mm).astype(np.int64)
    if cells.max() >= 1 << 21:
        raise CalculationRefused(f"cloud too large for {voxel_mm} mm cells")
    keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
    _, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse).astype(np.float64)
    return np.stack([np.bincount(inverse, weights=points[:, axis]) / counts for axis in range(3)], axis=1)


@dataclass(frozen=True)
class OverlapPoints:
    """Saved overlap points, or the reason the scan's points cannot be shown."""

    points: np.ndarray | None
    problem: str = ""
    needs_compute: bool = False


def read_overlap_points(root: str | Path, scan: Scan, voxel_mm: float, *, source_identity=None, should_stop=None):
    """Read the saved points without changing files, and identify results Compute overlaps can restore."""
    root = Path(root)
    array_path, identity_path = registration_points_paths(root, scan.id, voxel_mm)
    try:
        source = resolve_cloud_path(root, scan)
        if not source.is_file():
            return OverlapPoints(None, f"The point cloud for {scan.id} could not be found.")
        if not array_path.is_file() or not identity_path.is_file():
            return _points_need_compute(scan, source)
        if source_identity is None:
            source_identity = cloud_identity(source, memo_dir=array_path.parent, write_memo=False, should_stop=should_stop)
    except (OSError, ValueError):
        return OverlapPoints(None, f"The point cloud for {scan.id} could not be read.")
    with project_reader(root):
        try:
            if same_cloud(load_cache(identity_path, "register_points", 1), source_identity, root, scan):
                points = np.load(array_path, allow_pickle=False, mmap_mode="r")
                return OverlapPoints(validate_xyz(points, array_path))
        except (EOFError, OSError, ValueError):
            pass
    return _points_need_compute(scan, source)


def _points_need_compute(scan, source):
    try:
        check_ply(source)
    except FileNotFoundError:
        return OverlapPoints(None, f"The point cloud for {scan.id} could not be found.")
    except (OSError, ValueError):
        return OverlapPoints(None, f"The point cloud for {scan.id} could not be read.")
    return OverlapPoints(None, f"Compute overlaps to show the overlap points for {scan.id}.", needs_compute=True)


def prepare_overlap_points(root: Path, scan: Scan, voxel_mm: float, source) -> np.ndarray:
    """Ensure the saved overlap points come from the scan's current point file."""
    verify_overlap_cloud(scan.id, source)
    available = read_overlap_points(root, scan, voxel_mm, source_identity=source.identity)
    if available.points is not None:
        return available.points
    array_path, identity_path = registration_points_paths(root, scan.id, voxel_mm)
    points = voxel_downsample(read_ply_xyz(source.path), voxel_mm)
    with project_update(root, (array_path, identity_path)):
        verify_overlap_cloud(scan.id, source)
        array_path.parent.mkdir(parents=True, exist_ok=True)
        write_npy_atomic(array_path, points)
        store_cache(identity_path, "register_points", 1, source.identity)
    return points


@dataclass
class ReusableEdges:
    """What a saved edge index still gives for the clouds and settings now."""

    fresh: set[str]  # scans whose cloud is the one the index was computed with
    pairs: dict  # validated records between fresh scans
    centers: dict[str, list]  # saved centres of fresh scans
    todo: list[tuple[str, str]]  # pairs (scans.json order) compute_edges has to compute
    prior: dict = field(default_factory=dict)  # Verified poses from an index that still needs new overlap estimates.
    unverified_generation: bool = False


def reusable_edges(index: dict | None, fps: dict[str, dict], key: str, root: Path,
                   scans_by_id: dict[str, Scan], records: dict) -> ReusableEdges:
    """The rule of reuse: a pair is reused when the index was computed with the settings ``key``
    and both its scans' clouds are unchanged; every other pair is to compute."""
    fresh: set[str] = set()
    pairs: dict[tuple[str, str], dict] = {}
    centers: dict[str, list] = {}
    prior = {}
    unverified = False
    if index is not None and edge_key(index.get("params")) == key:
        recorded = index.get("scans", {})
        fresh = {sid for sid, fp in fps.items() if same_cloud(recorded.get(sid), fp, root, scans_by_id[sid])}
        pairs = {pair: record for pair, record in records.items()
                 if record.attachment_valid and pair[0] in fresh and pair[1] in fresh}
        centers = {k: v for k, v in index.get("centers", {}).items() if k in fresh}
        unverified = not overlap_generation_ready(index)
        if unverified:
            prior, pairs = pairs, {}
    todo = [p for p in itertools.combinations(list(fps), 2) if p not in pairs]
    return ReusableEdges(fresh, pairs, centers, todo, prior, unverified)


def prepare_review_geometry(root, scans, edges, prepare_points, progress, cancelled):
    """Prepare the visible overlap points and exact Review blocks for reused and new pairs."""
    needed = {scan for pair, edge in edges.records.items() if edge.result is not None for scan in pair}
    for scan_id, scan in scans.items():
        if cancelled is not None and cancelled():
            return
        if scan_id not in needed:
            continue
        try:
            prepare_points(scan)
        except (OSError, ValueError) as error:
            if progress is not None:
                progress(f"Overlap points unavailable for {scan_id}: {error}", 1.0)
        path = resolve_cloud_path(root, scan)
        if load_blocks(root, scan_id, path, exact=True) is not None:
            continue
        if progress is not None:
            progress(f"Preparing Review blocks for {scan_id}", 1.0)
        try:
            blocks = build_blocks(root, scan_id, path, should_stop=cancelled)
        except (OSError, ValueError) as error:
            if progress is not None:
                progress(f"Review blocks unavailable for {scan_id}: {error}", 1.0)
        else:
            if blocks is None and progress is not None and not (cancelled and cancelled()):
                progress(f"Review blocks unavailable for {scan_id}", 1.0)
