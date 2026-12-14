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

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import cloud_identity, legacy_record_matches, prepare_cloud_identity
from cloudet.data.settings import RegistrationParams
from cloudet.data.scans import Scan, load_scans, resolve_cloud_path

__all__ = ["EdgeFreshness", "ReusableEdges", "edge_freshness", "reusable_edges", "same_cloud", "scan_cloud_identity"]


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
    if not isinstance(recorded, dict):
        return False
    if "cloud" in recorded and "mtime_ns" in recorded:  # written before the identity was by content
        return legacy_record_matches(recorded, resolve_cloud_path(root, scan), path_key="cloud", size_key="size")
    return recorded == fp


@dataclass
class ReusableEdges:
    """What a saved edge index still gives for the clouds and settings now."""

    fresh: set[str]  # scans whose cloud is the one the index was computed with
    pairs: dict  # validated records between fresh scans
    centers: dict[str, list]  # saved centres of fresh scans
    todo: list[tuple[str, str]]  # pairs (scans.json order) compute_edges has to compute


def reusable_edges(index: dict | None, fps: dict[str, dict], key: dict, root: Path,
                   scans_by_id: dict[str, Scan], records: dict) -> ReusableEdges:
    """The rule of reuse: a pair is reused when the index was computed with the settings ``key``
    and both its scans' clouds are unchanged; every other pair is to compute."""
    fresh: set[str] = set()
    pairs: dict[tuple[str, str], dict] = {}
    centers: dict[str, list] = {}
    if index is not None and index.get("params") == key:
        recorded = index.get("scans", {})
        fresh = {sid for sid, fp in fps.items() if same_cloud(recorded.get(sid), fp, root, scans_by_id[sid])}
        pairs = {pair: record for pair, record in records.items()
                 if record.attachment_valid and pair[0] in fresh and pair[1] in fresh}
        centers = {k: v for k, v in index.get("centers", {}).items() if k in fresh}
    todo = [p for p in itertools.combinations(list(fps), 2) if p not in pairs]
    return ReusableEdges(fresh, pairs, centers, todo)


@dataclass
class EdgeFreshness:
    """How the saved ICP edges stand against the clouds and the ICP settings now (read only)."""

    computed: bool  # an edge index exists
    stale_scans: list[str] = field(default_factory=list)  # enabled scans whose cloud is not the one used
    params_changed: bool = False  # the ICP settings differ from the ones the edges were computed with
    legacy_unverified: bool = False  # recorded in the older form, by a path that is not the cloud's now
    missing_pairs: list[tuple[str, str]] = field(default_factory=list)  # to compute although nothing changed
    todo: list[tuple[str, str]] = field(default_factory=list)  # every pair compute_edges would compute

    @property
    def stale(self) -> bool:
        return not self.computed or bool(self.todo)


def edge_freshness(root: str | Path, params: RegistrationParams | None = None) -> EdgeFreshness:
    """Whether :func:`~cloudet.register.overlaps.compute_edges` would compute anything, by its own rule
    (:func:`reusable_edges`), without writing a cloud identity memo."""
    # The overlap index uses this cache to locate its saved point files.
    from cloudet.register.overlaps import edge_key, indexed_edges

    root = Path(root)
    params = params or RegistrationParams()
    scans = load_scans(root)
    if scans is None:
        return EdgeFreshness(computed=False)
    index, saved = indexed_edges(root, scans)
    if index is None:
        return EdgeFreshness(computed=False)
    enabled = scans.enabled()
    by_id = {s.id: s for s in enabled}
    fps: dict[str, dict] = {}
    for s in enabled:
        try:
            fps[s.id] = scan_cloud_identity(root, s, write_memo=False)
        except OSError:  # the cloud is missing: it cannot match
            fps[s.id] = {"missing": str(resolve_cloud_path(root, s))}
    key = edge_key(params)
    r = reusable_edges(index, fps, key, root, by_id, saved.records)
    params_changed = index.get("params") != key
    stale = [] if params_changed else [sid for sid in fps if sid not in r.fresh]
    recorded = index.get("scans", {})
    legacy = any(isinstance(recorded.get(sid), dict) and "mtime_ns" in recorded[sid] for sid in stale)
    missing = [] if params_changed else [p for p in r.todo if p[0] in r.fresh and p[1] in r.fresh]
    return EdgeFreshness(True, stale, params_changed, legacy, missing, r.todo)
