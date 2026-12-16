"""ICP edges between the scans of a multi-scan project: computed, cached and read back.

:func:`compute_edges` reuses a cached pair while the contents of both clouds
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

from cloudet.data.settings import RegistrationParams, load_settings
from cloudet.data.project_updates import project_update
from cloudet.data.files import (
    FileLock,
    FileVersion,
    copy_atomic,
    project_reader,
    project_writer,
    read_bytes,
)
from cloudet.data.formats import UnsupportedOverlapSources
from cloudet.register.icp import IcpOptions, pair_icp
from cloudet.register.overlap_cache import (
    capture_overlap_cloud, edge_key, prepare_overlap_points, prepare_review_geometry,
    reusable_edges, scan_cloud_identity, verify_overlap_cloud,
)
from cloudet.register.overlap_grid import estimate_overlap
from cloudet.data.overlap_files import (
    OVERLAP_INDEX_STATISTICS, IcpResult, OverlapResultReceipt, overlap_attachment_name, overlap_generation_ready,
    read_current_indexed_overlap, read_overlap_index,
    write_overlap_index, write_overlap_result,
)
from cloudet.data.osfiles import glob_files
from cloudet.data.scans import ScanSet, load_scans, resolve_cloud_path, scans_path

from cloudet.data.registration_files import edges_dir

__all__ = [
    "EDGE_KEYS",
    "Progress",
    "EdgeRecord",
    "EdgeSet",
    "estimate_overlap",
    "overlap_conditions",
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
    result_receipt: OverlapResultReceipt | None = field(default=None, repr=False, compare=False)

    def acceptance(self, params: RegistrationParams) -> tuple[bool, str]:
        """Whether the edge enters the adjustment, and why not."""
        if self.status != "ok" or self.result is None:
            return False, self.message or self.status.replace("_", " ")
        result = self.result
        if result.n_blocks < params.min_blocks:
            return False, f"{result.n_blocks} blocks < {params.min_blocks}"
        if result.n_inliers < params.min_inliers:
            return False, f"{result.n_inliers} inliers < {params.min_inliers}"
        return True, ""


@dataclass
class EdgeSet:
    """Edges of the enabled scans and the scan centers (thinned-cloud means)."""

    records: dict[tuple[str, str], EdgeRecord] = field(default_factory=dict)
    centers: dict[str, np.ndarray] = field(default_factory=dict)

    def accepted(self, params: RegistrationParams) -> list[EdgeRecord]:
        """Return the saved pairs that meet the adjustment requirements."""
        return [record for record in self.records.values() if record.acceptance(params)[0]]


def overlap_conditions(params: RegistrationParams) -> dict:
    """Return the settings fields written with a generation of overlaps."""
    return {k: getattr(params, "icp_block_mm" if k == "block_mm" else k) for k in EDGE_KEYS}


def read_index(root: Path, *, strict: bool = False) -> dict | None:
    """Read the overlap index, optionally reporting damage to a caller that displays it."""
    try:
        return read_overlap_index(edges_dir(root) / "index.json")[0]
    except FileNotFoundError:
        return None
    except UnsupportedOverlapSources:
        raise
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
    except UnsupportedOverlapSources:
        raise
    except (OSError, ValueError):
        doc, attachments = None, {}
    if required_for is not None and (doc is None or edge_key(doc.get("params")) != edge_key(overlap_conditions(required_for))):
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
        missing = pairs - loaded
        if missing:
            invalid = next((record for pair, record in out.records.items() if frozenset(pair) in missing), None)
            reason = "" if invalid is None else f" {invalid.source} – {invalid.target}: {invalid.message}."
            raise CalculationRefused(f"ICP overlaps are incomplete.{reason} Run Compute overlaps.")
    return out


def indexed_edges(root, scans, *, folder=None, rebuilding=False):
    """Read the index and its validated attachments from the same generation."""
    folder = edges_dir(root) if folder is None else folder
    with project_reader(root):
        try:
            index, attachments = read_overlap_index(folder / "index.json")
        except UnsupportedOverlapSources:
            if not rebuilding:
                raise
            return None, EdgeSet()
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
    try:
        index = read_index(Path(root))
    except UnsupportedOverlapSources as error:
        return str(error)
    if index is None:
        return ""
    if edge_key(index.get("params")) != edge_key(overlap_conditions(params)):
        return "ICP settings have changed. Run Compute overlaps."
    if not overlap_generation_ready(index):
        return ("The saved overlap inputs could not be verified. Computing them again can "
                "invalidate checks and comparisons of earlier solutions.")
    return ""


@lru_cache(maxsize=_BROWSER_CACHE_ENTRIES)
def _browser_records(root: Path, ids: frozenset[str], contents: bytes) -> EdgeSet | None:
    folder = edges_dir(root)
    try:
        index, attachments = read_overlap_index(folder / "index.json", contents=contents)
    except UnsupportedOverlapSources:
        raise
    except (OSError, ValueError):
        return None
    return _records_for_index(root, folder, index, ids, attachments)


def _records_for_index(root, folder, doc, ids, attachments) -> EdgeSet:
    centers = {scan: np.asarray(center, float) for scan, center in doc.get("centers", {}).items() if scan in ids}
    overlaps = EdgeSet(centers=centers)
    for row in doc.get("pairs", []):
        source, target = row["source"], row["target"]
        if source not in ids or target not in ids:
            continue
        record = EdgeRecord(source, target, row["status"], int(row.get("overlap_points", 0)), row.get("message", ""))
        try:
            if record.status == "ok":
                record.result, record.result_file, record.result_receipt = read_current_indexed_overlap(
                    root, folder, row, attachments,
                )
            elif OVERLAP_INDEX_STATISTICS & row.keys():
                raise ValueError("the index records statistics for an overlap without a result")
        except FileNotFoundError:
            record.status, record.message = "failed", "cached result missing"
            record.attachment_valid = False
        except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile) as error:
            record.status, record.message = "failed", f"cached result invalid: {error}"
            record.attachment_valid = False
        overlaps.records[(source, target)] = record
    return overlaps


@dataclass
class EdgeFreshness:
    """How the saved ICP edges stand against the clouds and the ICP settings now (read only)."""

    computed: bool  # an edge index exists
    stale_scans: list[str] = field(default_factory=list)  # enabled scans whose cloud is not the one used
    params_changed: bool = False  # the ICP settings differ from the ones the edges were computed with
    missing_pairs: list[tuple[str, str]] = field(default_factory=list)  # to compute although nothing changed
    todo: list[tuple[str, str]] = field(default_factory=list)  # every pair compute_edges would compute
    unverified_generation: bool = False

    @property
    def stale(self) -> bool:
        """Report whether the overlap index is absent or more pairs need computation."""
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
    key = edge_key(overlap_conditions(params))
    index, saved = overlap_resume_input(root, scans, key, published, current)
    scan_by_id = {scan.id: scan for scan in scans.enabled()}
    params_changed = published is not None and edge_key(published.get("params")) != key
    if index is None or edge_key(index.get("params")) != key:
        return EdgeFreshness(published is not None, params_changed=params_changed,
                             todo=list(itertools.combinations(scan_by_id, 2)))
    fingerprints: dict[str, dict] = {}
    for scan in scan_by_id.values():
        try:
            fingerprints[scan.id] = scan_cloud_identity(root, scan, write_memo=False)
        except OSError:  # the cloud is missing: it cannot match
            fingerprints[scan.id] = {"missing": str(resolve_cloud_path(root, scan))}
    reuse = reusable_edges(index, fingerprints, key, saved.records)
    stale = [scan_id for scan_id in fingerprints if scan_id not in reuse.fresh]
    missing = ([] if reuse.unverified_generation else
               [pair for pair in reuse.todo if pair[0] in reuse.fresh and pair[1] in reuse.fresh])
    return EdgeFreshness(published is not None, stale, params_changed, missing, reuse.todo,
                         reuse.unverified_generation)


def compute_edges(
    root: str | Path,
    params: RegistrationParams | None = None,
    *,
    force: bool = False,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
    expected_conditions: str | None = None,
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
    saved_conditions = edge_key(overlap_conditions(load_settings(root).registration))
    if expected_conditions is not None and expected_conditions != saved_conditions:
        raise CalculationRefused("ICP settings changed. Compute overlaps again.")
    catalogue_version = FileVersion.at_path(scans_path(root))
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    enabled_scans = {scan.id: scan for scan in scans.enabled()}
    published_index, published_overlaps = indexed_edges(root, scans, rebuilding=True)
    if cancelled is not None and cancelled():
        return published_overlaps

    sources = {scan_id: capture_overlap_cloud(root, scan) for scan_id, scan in enabled_scans.items()}
    fingerprints = {scan_id: source.identity for scan_id, source in sources.items()}
    conditions = overlap_conditions(params)
    key = edge_key(conditions)
    pending = edges_dir(root) / _PENDING_FOLDER
    index, saved = (overlap_resume_input(root, scans, key, published_index, published_overlaps, rebuilding=True)
                    if not force else (None, EdgeSet()))
    reuse = reusable_edges(index, fingerprints, key, saved.records)
    clouds: dict[str, np.ndarray] = {}

    def prepare_points(scan):
        if scan.id not in clouds:
            prepare_overlap_points(root, scan, params.voxel_mm, sources[scan.id])

    if (index is published_index and published_index is not None
            and _published_overlaps_ready(published_index, reuse, fingerprints, key)):
        with project_reader(root):
            _require_overlap_inputs(root, sources, catalogue_version, saved_conditions)
        prepare_review_geometry(root, enabled_scans, published_overlaps, prepare_points, progress, cancelled)
        if progress and not (cancelled is not None and cancelled()):
            progress("The saved overlaps are up to date.", 1.0)
        return published_overlaps
    pairs = list(itertools.combinations(enabled_scans, 2))
    pending_pairs = reuse.todo

    def cloud(scan_id: str) -> np.ndarray:
        if scan_id not in clouds:
            if progress:
                progress(f"reading {scan_id}", completed_count / max(len(pending_pairs), 1))
            clouds[scan_id] = prepare_overlap_points(root, enabled_scans[scan_id], params.voxel_mm, sources[scan_id])
        return clouds[scan_id]

    overlaps = EdgeSet()
    completed_count = 0
    for scan_id in fingerprints:
        if scan_id in reuse.centers:
            overlaps.centers[scan_id] = np.asarray(reuse.centers[scan_id], float)
        else:
            overlaps.centers[scan_id] = cloud(scan_id).mean(axis=0)
    overlaps.records.update((pair, replace(reuse.pairs[pair])) for pair in pairs if pair in reuse.pairs)

    if pending_pairs:
        _start_pending_overlaps(root, pending, overlaps, fingerprints, conditions)
    for source, target in pending_pairs:
        if cancelled is not None and cancelled():
            return published_overlaps
        if progress:
            progress(f"ICP {source} → {target}", completed_count / len(pending_pairs))
        record = _compute_pair(source, target, cloud(source), cloud(target), params, prior=reuse.prior.get((source, target)))
        overlaps.records[(source, target)] = record
        with project_writer(root):
            for scan_id in (source, target):
                verify_overlap_cloud(scan_id, sources[scan_id])
            _store_pair_result(pending, record)
            write_overlap_index(root, pending, overlaps, fingerprints, conditions)
        completed_count += 1
    if cancelled is not None and cancelled():
        return published_overlaps
    with project_writer(root):
        _require_overlap_inputs(root, sources, catalogue_version, saved_conditions)
        _publish_overlaps(root, pending, overlaps, sources, conditions)
    prepare_review_geometry(root, enabled_scans, overlaps, prepare_points, progress, cancelled)
    if progress:
        progress("edges done", 1.0)
    return overlaps


def _start_pending_overlaps(root, pending, overlaps, fingerprints, conditions):
    """Keep reusable pairs together as the starting point for a resumable run."""
    with project_writer(root):
        for record in overlaps.records.values():
            _store_pair_result(pending, record)
        write_overlap_index(root, pending, overlaps, fingerprints, conditions)


def _published_overlaps_ready(index, reuse, fingerprints, key):
    return (edge_key(index.get("params")) == key and not reuse.unverified_generation and not reuse.todo
            and set(reuse.centers) == fingerprints.keys() and index.get("scans", {}).keys() == fingerprints.keys())


def _require_overlap_inputs(root, sources, catalogue_version, saved_conditions):
    for sid, source in sources.items():
        verify_overlap_cloud(sid, source)
    if (catalogue_version != FileVersion.at_path(scans_path(root))
            or edge_key(overlap_conditions(load_settings(root).registration)) != saved_conditions):
        raise CalculationRefused("Scans or ICP settings changed. Compute overlaps again.")


def overlap_resume_input(root, scans, key, published, current, *, rebuilding=False):
    """Resume matching work, falling back to the published overlap generation."""
    index, staged = indexed_edges(root, scans, folder=edges_dir(root) / _PENDING_FOLDER, rebuilding=rebuilding)
    return (index, staged) if index is not None and edge_key(index.get("params")) == key else (published, current)


def _store_pair_result(folder, record):
    destination = folder / overlap_attachment_name(record.source, record.target)
    if record.result is None or record.result_file == destination:
        return
    if record.result_file is None:
        record.result_receipt = write_overlap_result(destination, record.result)
    else:
        copy_atomic(record.result_file, destination)
    record.result_file = destination


def _publish_overlaps(root, pending, overlaps, sources, conditions):
    folder = edges_dir(root)
    records = tuple(record for record in overlaps.records.values()
                    if record.result is not None and (record.result_file is None or record.result_file.parent != folder))
    changed = tuple(folder / overlap_attachment_name(record.source, record.target) for record in records)
    targets = (folder / "index.json", *changed)
    with project_update(root, targets):
        for record in records:
            _store_pair_result(folder, record)
        fingerprints = {sid: source.identity for sid, source in sources.items()}
        write_overlap_index(root, folder, overlaps, fingerprints, conditions)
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
            return EdgeRecord(source, target, "ok", overlap, prior.message, prior.result, prior.result_file,
                              result_receipt=prior.result_receipt)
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
