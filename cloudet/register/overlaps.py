"""ICP edges between the scans of a multi-scan project: computed, cached and read back.

:func:`compute_edges` reuses a cached pair while both clouds (path, size, modification time)
and the ICP settings are unchanged; the shared overlap error and the acceptance gates are applied at the adjustment."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile
from typing import Callable

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused

from cloudet.data.cache_paths import registration_points_paths
from cloudet.core.plyio import read_ply_xyz, validate_xyz
from cloudet.data.settings import RegistrationParams, load_settings
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.project_updates import project_update
from cloudet.data.files import (
    FileLock,
    FileVersion,
    copy_atomic,
    project_reader,
    project_writer,
    read_bytes,
    write_npy_atomic,
)
from cloudet.register.icp import IcpOptions, pair_icp
from cloudet.register.overlap_cache import capture_overlap_cloud, prepare_review_blocks, reusable_edges, same_cloud, scan_cloud_identity, verify_overlap_cloud
from cloudet.register.overlap_grid import estimate_overlap
from cloudet.data.overlap_files import (
    IcpResult, overlap_attachment_name, overlap_generation_ready, previous_overlap_name_counts, read_indexed_overlap,
    read_overlap_index,
    write_overlap_index, write_overlap_result,
)
from cloudet.data.osfiles import glob_files
from cloudet.data.scans import Scan, ScanSet, load_scans, resolve_cloud_path, scans_path

from cloudet.data.registration_files import edges_dir
from cloudet.data.formats import load_cache, store_cache

__all__ = [
    "EDGE_KEYS",
    "Progress",
    "EdgeRecord",
    "EdgeSet",
    "voxel_downsample",
    "estimate_overlap",
    "edge_key",
    "read_index",
    "edge_freshness",
    "load_edges",
    "compute_edges",
]



# Settings that change the ICP result (a cached pair is reused only if equal).
EDGE_KEYS = ("voxel_mm", "overlap_mm", "min_overlap_points", "block_mm", "max_iterations")

# Keep a small number of recently displayed overlap catalogs.
_BROWSER_CACHE_ENTRIES = 4
_PENDING_FOLDER = "pending"  # Incomplete results can resume computation without replacing the saved index.

Progress = Callable[[str, float], None]


@dataclass
class EdgeRecord:
    """One scan pair. ``status``: ``ok``, ``no_overlap`` or ``failed`` (ICP error)."""

    source: str
    target: str
    status: str
    overlap_points: int = 0
    message: str = ""
    result: IcpResult | None = None
    result_file: Path | None = None
    attachment_valid: bool = True

    def acceptance(self, params: RegistrationParams) -> tuple[bool, str]:
        """Whether the edge enters the adjustment, and why not."""
        if self.status != "ok" or self.result is None:
            return False, self.message or self.status.replace("_", " ")
        r = self.result
        if r.n_blocks < params.min_blocks:
            return False, f"{r.n_blocks} blocks < {params.min_blocks}"
        if r.n_inliers < params.min_inliers:
            return False, f"{r.n_inliers} inliers < {params.min_inliers}"
        return True, ""


@dataclass
class EdgeSet:
    """Edges of the enabled scans and the scan centers (thinned-cloud means)."""

    records: dict[tuple[str, str], EdgeRecord] = field(default_factory=dict)
    centers: dict[str, np.ndarray] = field(default_factory=dict)

    def accepted(self, params: RegistrationParams) -> list[EdgeRecord]:
        return [r for r in self.records.values() if r.acceptance(params)[0]]


def voxel_downsample(xyz: np.ndarray, voxel_mm: float) -> np.ndarray:
    """Mean of the points in each ``voxel_mm`` cube."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(xyz) == 0 or voxel_mm <= 0:
        return xyz.copy()
    _, inverse = np.unique(_voxel_keys(xyz, voxel_mm), return_inverse=True)
    inverse = inverse.ravel()
    n = np.bincount(inverse).astype(np.float64)
    return np.stack([np.bincount(inverse, weights=xyz[:, k]) / n for k in range(3)], axis=1)


def _voxel_keys(xyz: np.ndarray, cell: float, origin=None) -> np.ndarray:
    lo = xyz.min(axis=0) if origin is None else origin
    ijk = np.floor((xyz - lo) / cell).astype(np.int64)
    if ijk.size and ijk.max() >= 1 << 21:
        raise CalculationRefused(f"cloud too large for {cell} mm cells")
    return _pack(ijk)


def _pack(ijk: np.ndarray) -> np.ndarray:
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def _thinned_cloud(root: Path, scan: Scan, voxel_mm: float, source) -> np.ndarray:
    """Thinned cloud of ``scan``, cached in ``scans/<id>/cache``."""
    npy, meta = registration_points_paths(root, scan.id, voxel_mm)
    verify_overlap_cloud(scan.id, source)
    with project_reader(root):
        if npy.is_file() and meta.is_file():
            try:
                if same_cloud(load_cache(meta, "register_points", 1), source.identity, root, scan):
                    return validate_xyz(np.load(npy, allow_pickle=False), npy)
            except (OSError, ValueError):
                pass
    xyz = voxel_downsample(read_ply_xyz(source.path), voxel_mm)
    with project_update(root, (npy, meta)):
        verify_overlap_cloud(scan.id, source)
        npy.parent.mkdir(parents=True, exist_ok=True)
        write_npy_atomic(npy, xyz)
        store_cache(meta, "register_points", 1, source.identity)
    return xyz


def edge_key(params: RegistrationParams) -> dict:
    return {k: getattr(params, "icp_block_mm" if k == "block_mm" else k) for k in EDGE_KEYS}


def read_index(root: Path, *, strict: bool = False) -> dict | None:
    """Read the overlap index, optionally reporting damage to a caller that displays it."""
    try:
        return read_overlap_index(edges_dir(root) / "index.json")[0]
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        if strict:
            raise
        return None


def load_edges(root: str | Path, scans: ScanSet | None = None, *,
               required_for: RegistrationParams | None = None, exclude_scans=()) -> EdgeSet | None:
    """Read cached overlaps and, when requested, verify the pairs needed to adjust."""
    root = Path(root)
    with project_reader(root):
        return _load_edges(root, scans, required_for=required_for, exclude_scans=exclude_scans)


def _load_edges(root, scans, *, required_for, exclude_scans):
    folder = edges_dir(root)
    try:
        doc, attachments = read_overlap_index(folder / "index.json")
    except (OSError, ValueError):
        doc, attachments = None, {}
    if required_for is not None and (doc is None or doc.get("params") != edge_key(required_for)):
        message = "ICP overlaps have not been computed" if doc is None else "ICP settings have changed"
        raise CalculationRefused(f"{message}. Run Compute overlaps.")
    if doc is None:
        return None
    scans = scans if scans is not None else load_scans(root)
    ids = {s.id for s in scans.enabled()} if scans is not None else set()
    out = _records_for_index(root, folder, doc, ids, attachments)
    if required_for is not None:
        positions = scans.position_representatives()
        needed = ids - set(exclude_scans)
        pairs = {frozenset((source, target)) for source, target in itertools.combinations(sorted(needed), 2)
                 if positions[source] != positions[target]}
        loaded = {frozenset(pair) for pair, record in out.records.items() if record.attachment_valid}
        if pairs - loaded:
            raise CalculationRefused("ICP overlaps are incomplete. Run Compute overlaps.")
    return out


def indexed_edges(root, scans, *, folder=None):
    """Read the index and its validated attachments from the same generation."""
    folder = edges_dir(root) if folder is None else folder
    with project_reader(root):
        try:
            index, attachments = read_overlap_index(folder / "index.json")
        except (OSError, ValueError):
            return None, EdgeSet()
        return index, _records_for_index(root, folder, index, {scan.id for scan in scans.enabled()}, attachments)


def load_edges_for_browser(root: str | Path, scans: ScanSet) -> EdgeSet | None:
    """Reuse the loaded rows until the index or the enabled scans change."""
    root = Path(root).resolve()
    path = edges_dir(root) / "index.json"
    with project_reader(root):
        try:
            contents = read_bytes(path)
        except FileNotFoundError:
            return load_edges(root, scans)
        except OSError:
            return None
        return _browser_records(root, frozenset(scan.id for scan in scans.enabled()), contents)


def overlap_refresh_note(root: str | Path, params: RegistrationParams) -> str:
    """Explain when computing would supersede the saved overlap inputs."""
    index = read_index(Path(root))
    if index is None:
        return ""
    if index.get("params") != edge_key(params):
        return "ICP settings have changed. Run Compute overlaps."
    if not overlap_generation_ready(index):
        return ("Run cloudet migrate to check whether these overlaps can be kept. Computing them again can "
                "invalidate checks and comparisons of earlier solutions.")
    return ""


@lru_cache(maxsize=_BROWSER_CACHE_ENTRIES)
def _browser_records(root: Path, ids: frozenset[str], contents: bytes) -> EdgeSet | None:
    folder = edges_dir(root)
    try:
        index, attachments = read_overlap_index(folder / "index.json", contents=contents)
    except (OSError, ValueError):
        return None
    return _records_for_index(root, folder, index, ids, attachments)


def _records_for_index(root, folder, doc, ids, attachments) -> EdgeSet:
    out = EdgeSet(centers={k: np.asarray(v, float) for k, v in doc.get("centers", {}).items() if k in ids})
    pairs = doc.get("pairs", [])
    older_name_counts = previous_overlap_name_counts(pairs)
    for row in pairs:
        source, target = row["source"], row["target"]
        if source not in ids or target not in ids:
            continue
        rec = EdgeRecord(source, target, row["status"], int(row.get("overlap_points", 0)), row.get("message", ""))
        if rec.status == "ok":
            try:
                rec.result, rec.result_file = read_indexed_overlap(root, folder, row, older_name_counts, attachments)
            except (OSError, KeyError, ValueError, BadZipFile):
                rec.status, rec.message = "failed", "cached result missing"
                rec.attachment_valid = False
        out.records[(source, target)] = rec
    return out


@dataclass
class EdgeFreshness:
    """How the saved ICP edges stand against the clouds and the ICP settings now (read only)."""

    computed: bool  # an edge index exists
    stale_scans: list[str] = field(default_factory=list)  # enabled scans whose cloud is not the one used
    params_changed: bool = False  # the ICP settings differ from the ones the edges were computed with
    cloud_location_unverified: bool = False  # A path-based identity could not be checked.
    missing_pairs: list[tuple[str, str]] = field(default_factory=list)  # to compute although nothing changed
    todo: list[tuple[str, str]] = field(default_factory=list)  # every pair compute_edges would compute
    unverified_generation: bool = False

    @property
    def stale(self) -> bool:
        return not self.computed or bool(self.todo)


def edge_freshness(root: str | Path, params: RegistrationParams | None = None) -> EdgeFreshness:
    """Whether :func:`~cloudet.register.overlaps.compute_edges` would compute anything, by its own rule
    (:func:`reusable_edges`), without writing a cloud identity memo."""
    root = Path(root)
    params = params or RegistrationParams()
    scans = load_scans(root)
    if scans is None:
        return EdgeFreshness(computed=False)
    published, current = indexed_edges(root, scans)
    key = edge_key(params)
    index, saved = overlap_resume_input(root, scans, key, published, current)
    scan_by_id = {scan.id: scan for scan in scans.enabled()}
    params_changed = published is not None and published.get("params") != key
    if index is None or index.get("params") != key:
        return EdgeFreshness(published is not None, params_changed=params_changed,
                             todo=list(itertools.combinations(scan_by_id, 2)))
    fingerprints: dict[str, dict] = {}
    for scan in scan_by_id.values():
        try:
            fingerprints[scan.id] = scan_cloud_identity(root, scan, write_memo=False)
        except OSError:  # the cloud is missing: it cannot match
            fingerprints[scan.id] = {"missing": str(resolve_cloud_path(root, scan))}
    reuse = reusable_edges(index, fingerprints, key, root, scan_by_id, saved.records)
    stale = [scan_id for scan_id in fingerprints if scan_id not in reuse.fresh]
    recorded = index.get("scans", {})
    location_unverified = any(isinstance(recorded.get(scan_id), dict) and "mtime_ns" in recorded[scan_id]
                              for scan_id in stale)
    missing = ([] if reuse.unverified_generation else
               [pair for pair in reuse.todo if pair[0] in reuse.fresh and pair[1] in reuse.fresh])
    return EdgeFreshness(published is not None, stale, params_changed, location_unverified, missing, reuse.todo,
                         reuse.unverified_generation)


def compute_edges(
    root: str | Path,
    params: RegistrationParams | None = None,
    *,
    force: bool = False,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
    expected_conditions: dict | None = None,
) -> EdgeSet:
    """ICP over every pair of enabled scans that overlaps.

    Pairs follow the ``scans.json`` order (earlier scan = source). Cached
    pairs are reused unless ``force``. An incomplete run saves its pairs for
    resuming while the published overlaps remain available.
    """
    root = Path(root)
    if not (root / "scans.json").is_file():
        raise FileNotFoundError(f"no scans.json in {root}")
    folder = edges_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    writer = FileLock(folder.parent / ".overlaps.lock")
    if not writer.acquire(wait=False):
        raise CalculationRefused("another operation is already computing overlaps")
    try:
        return _compute_edges(root, params, force=force, progress=progress, cancelled=cancelled,
                              expected_conditions=expected_conditions)
    finally:
        writer.release()


def _compute_edges(root, params, *, force, progress, cancelled, expected_conditions):
    params = params or RegistrationParams()
    saved_conditions = edge_key(load_settings(root).registration)
    if expected_conditions is not None and expected_conditions != saved_conditions:
        raise CalculationRefused("ICP settings changed. Compute overlaps again.")
    catalogue_version = FileVersion.at_path(scans_path(root))
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    enabled = scans.enabled()
    by_id = {s.id: s for s in enabled}
    published, current = indexed_edges(root, scans)
    if cancelled is not None and cancelled():
        return current

    sources = {sid: capture_overlap_cloud(root, scan) for sid, scan in by_id.items()}
    fps = {sid: source.identity for sid, source in sources.items()}
    key = edge_key(params)
    pending = edges_dir(root) / _PENDING_FOLDER
    index, saved = overlap_resume_input(root, scans, key, published, current) if not force else (None, EdgeSet())
    reuse = reusable_edges(index, fps, key, root, by_id, saved.records)
    if index is published and published is not None and _published_overlaps_ready(published, reuse, fps, key):
        with project_reader(root):
            _require_overlap_inputs(root, sources, catalogue_version, saved_conditions)
        prepare_review_blocks(root, by_id, current, progress, cancelled)
        if progress and not (cancelled is not None and cancelled()):
            progress("The saved overlaps are up to date.", 1.0)
        return current
    pairs = list(itertools.combinations(by_id, 2))
    todo = reuse.todo
    clouds: dict[str, np.ndarray] = {}

    def cloud(sid: str) -> np.ndarray:
        if sid not in clouds:
            if progress:
                progress(f"reading {sid}", done / max(len(todo), 1))
            clouds[sid] = _thinned_cloud(root, by_id[sid], params.voxel_mm, sources[sid])
        return clouds[sid]

    out = EdgeSet()
    done = 0
    for sid in fps:
        if sid in reuse.centers:
            out.centers[sid] = np.asarray(reuse.centers[sid], float)
        else:
            out.centers[sid] = cloud(sid).mean(axis=0)
    out.records.update((pair, replace(reuse.pairs[pair])) for pair in pairs if pair in reuse.pairs)

    if todo:
        with project_writer(root):
            for record in out.records.values():
                _store_pair_result(pending, record)
            write_overlap_index(root, pending, out, fps, key)
    for source, target in todo:
        if cancelled is not None and cancelled():
            return current
        if progress:
            progress(f"ICP {source} → {target}", done / len(todo))
        record = _compute_pair(source, target, cloud(source), cloud(target), params, prior=reuse.prior.get((source, target)))
        out.records[(source, target)] = record
        with project_writer(root):
            for sid in (source, target):
                verify_overlap_cloud(sid, sources[sid])
            _store_pair_result(pending, record)
            write_overlap_index(root, pending, out, fps, key)
        done += 1
    if cancelled is not None and cancelled():
        return current
    with project_writer(root):
        _require_overlap_inputs(root, sources, catalogue_version, saved_conditions)
        operation = record_operation("register.overlaps.compute", targets=tuple(f"scan:{scan_id}" for scan_id in fps),
                                     values={"settings": key, "source_clouds": fps})
        _publish_overlaps(root, pending, out, sources, key, operation)
    prepare_review_blocks(root, by_id, out, progress, cancelled)
    if progress:
        progress("edges done", 1.0)
    return out


def _published_overlaps_ready(index, reuse, fingerprints, key):
    return (index.get("params") == key and not reuse.unverified_generation and not reuse.todo
            and set(reuse.centers) == fingerprints.keys() and index.get("scans", {}).keys() == fingerprints.keys())


def _require_overlap_inputs(root, sources, catalogue_version, saved_conditions):
    for sid, source in sources.items():
        verify_overlap_cloud(sid, source)
    if (catalogue_version != FileVersion.at_path(scans_path(root))
            or edge_key(load_settings(root).registration) != saved_conditions):
        raise CalculationRefused("Scans or ICP settings changed. Compute overlaps again.")


def overlap_resume_input(root, scans, key, published, current):
    """Resume matching work, falling back to the published overlap generation."""
    index, staged = indexed_edges(root, scans, folder=edges_dir(root) / _PENDING_FOLDER)
    return (index, staged) if index is not None and index.get("params") == key else (published, current)


def _store_pair_result(folder, record):
    destination = folder / overlap_attachment_name(record.source, record.target)
    if record.result is None or record.result_file == destination:
        return
    if record.result_file is None:
        write_overlap_result(destination, record.result)
    else:
        copy_atomic(record.result_file, destination)
    record.result_file = destination


def _publish_overlaps(root, pending, overlaps, sources, conditions, operation):
    folder = edges_dir(root)
    records = tuple(record for record in overlaps.records.values()
                    if record.result is not None and (record.result_file is None or record.result_file.parent != folder))
    changed = tuple(folder / overlap_attachment_name(record.source, record.target) for record in records)
    targets = (folder / "index.json", *changed)
    with publish_project_actions(root, (operation,), targets) as provenance:
        for record in records:
            _store_pair_result(folder, record)
        fingerprints = {sid: source.identity for sid, source in sources.items()}
        write_overlap_index(root, folder, overlaps, fingerprints, conditions, inputs=(provenance,))
        for sid, source in sources.items():
            verify_overlap_cloud(sid, source)
    try:
        (pending / "index.json").unlink(missing_ok=True)
    except OSError:
        return  # Keep the copies while their index still names them.
    for path in glob_files(pending, "pair-*.npz"):
        try:
            path.unlink()
        except OSError:
            pass  # The saved index no longer depends on these optional copies.


def _compute_pair(source, target, source_points, target_points, params, *, prior=None):
    overlap = estimate_overlap(source_points, target_points, params.overlap_mm)
    if overlap >= params.min_overlap_points:
        if prior is not None and prior.result is not None:
            return EdgeRecord(source, target, "ok", overlap, prior.message, prior.result, prior.result_file)
        try:
            result = pair_icp(
                source_points, target_points,
                options=IcpOptions(
                    max_distance_mm=params.overlap_mm,
                    icp_block_mm=params.icp_block_mm,
                    max_iterations=params.max_iterations,
                ),
            )
        except ValueError as error:
            return EdgeRecord(source, target, "failed", overlap, str(error))
        return EdgeRecord(source, target, "ok", overlap, result=result)
    return EdgeRecord(source, target, "no_overlap", overlap)
