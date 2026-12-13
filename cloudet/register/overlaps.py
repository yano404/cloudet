"""ICP edges between the scans of a multi-scan project: computed, cached and read back.

:func:`compute_edges` reuses a cached pair while both clouds (path, size, modification time)
and the ICP settings are unchanged; the shared overlap error and the acceptance gates are applied at the adjustment."""

from __future__ import annotations

import itertools
from uuid import uuid4
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile
from typing import Callable

from io import BytesIO

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused

from cloudet.data.cache_paths import registration_points_paths
from cloudet.core.plyio import read_ply_xyz, validate_xyz
from cloudet.data.settings import RegistrationParams
from cloudet.data.files import (
    FileLock,
    project_reader,
    project_writer,
    read_bytes,
    write_atomic,
    write_npy_atomic,
)
from cloudet.register.icp import IcpOptions, IcpResult, pair_icp
from cloudet.register.overlap_cache import reusable_edges, same_cloud, scan_cloud_identity
from cloudet.data.scans import Scan, ScanSet, load_scans, resolve_cloud_path

from cloudet.data.registration_files import edges_dir
from cloudet.data.formats import EDGES, load_payload, store_payload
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
    "load_edges",
    "compute_edges",
]



# Settings that change the ICP result (a cached pair is reused only if equal).
EDGE_KEYS = ("voxel_mm", "overlap_mm", "min_overlap_points", "block_mm", "max_iterations")

# Keep a small number of recently displayed overlap catalogs.
_BROWSER_CACHE_ENTRIES = 4

# Every n-th source point probes the target in the overlap estimate.
_PROBE_STEP = 20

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


def estimate_overlap(source: np.ndarray, target: np.ndarray, radius_mm: float) -> int:
    """Approximate number of ``source`` points within ~``radius_mm`` of ``target``.

    Every ``_PROBE_STEP``-th source point is tested against the target's
    occupied ``radius_mm`` cells and their neighbours; the count is scaled back.
    """
    lo = np.minimum(source.min(axis=0), target.min(axis=0)) - 2 * radius_mm
    hi = np.maximum(source.max(axis=0), target.max(axis=0)) + 2 * radius_mm
    probe = source[::_PROBE_STEP]
    inside = np.all((probe >= target.min(axis=0) - radius_mm) & (probe <= target.max(axis=0) + radius_mm), axis=1)
    probe = probe[inside]
    if len(probe) == 0 or np.any((hi - lo) / radius_mm >= 1 << 21):
        return 0
    occupied = np.unique(_voxel_keys(target, radius_mm, lo))
    ijk = np.floor((probe - lo) / radius_mm).astype(np.int64)
    hit = np.zeros(len(probe), dtype=bool)
    for d in itertools.product((-1, 0, 1), repeat=3):
        keys = _pack(ijk + np.array(d))
        pos = np.searchsorted(occupied, keys)
        pos[pos == len(occupied)] = 0
        hit |= occupied[pos] == keys
    return int(hit.sum()) * _PROBE_STEP


def _thinned_cloud(root: Path, scan: Scan, voxel_mm: float, fp: dict) -> np.ndarray:
    """Thinned cloud of ``scan``, cached in ``scans/<id>/cache``."""
    npy, meta = registration_points_paths(root, scan.id, voxel_mm)
    if npy.is_file() and meta.is_file():
        try:
            if same_cloud(load_cache(meta, "register_points", 1), fp, root, scan):
                return validate_xyz(np.load(npy, allow_pickle=False), npy)
        except (OSError, ValueError):
            pass
    xyz = voxel_downsample(read_ply_xyz(resolve_cloud_path(root, scan)), voxel_mm)
    npy.parent.mkdir(parents=True, exist_ok=True)
    write_npy_atomic(npy, xyz)
    store_cache(meta, "register_points", 1, fp)
    return xyz


def _pair_file(source: str, target: str) -> str:
    return f"{source}__{target}.npz"


def _save_result(path: Path, r: IcpResult) -> None:
    def save(handle):
        np.savez(
            handle,
            transform=r.transform,
            information=r.information,
            information_origin=np.asarray(r.information_origin),
            shape_information=np.zeros((6, 6)) if r.shape_information is None else r.shape_information,
            stats=np.array([r.n_correspondences, r.n_inliers, r.n_information, r.n_blocks]),
            noise=np.array([r.rmse_mm, r.sigma_mm, r.fitness]),
        )
    write_atomic(path, save)


def _load_result(path: Path) -> IcpResult:
    with np.load(BytesIO(read_bytes(path))) as z:
        nc, ni, nn, nb = (int(v) for v in z["stats"])
        rmse, sigma, fitness = (float(v) for v in z["noise"])
        transform, information = z["transform"], z["information"]
        origin, shape = z["information_origin"], z["shape_information"]
        fields = ((transform, (4, 4)), (information, (6, 6)), (origin, (3,)), (shape, (6, 6)))
        if (not all(value.shape == size and value.dtype.kind in "fiu" and np.isfinite(value).all()
                    for value, size in fields)
                or not np.isfinite([rmse, sigma, fitness]).all()):
            raise CalculationRefused(f"{path.name}: malformed ICP result")
        return IcpResult(
            transform=transform,
            information=information,
            information_origin=tuple(float(v) for v in origin),
            n_correspondences=nc,
            n_inliers=ni,
            n_information=nn,
            rmse_mm=rmse,
            sigma_mm=sigma,
            fitness=fitness,
            n_blocks=nb,
            shape_information=shape,
        )


def edge_key(params: RegistrationParams) -> dict:
    return {k: getattr(params, "icp_block_mm" if k == "block_mm" else k) for k in EDGE_KEYS}


def read_index(root: Path, *, strict: bool = False) -> dict | None:
    """Read the overlap index, optionally reporting damage to a caller that displays it."""
    path = edges_dir(root) / "index.json"
    try:
        return load_payload(path, EDGES)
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
    doc = read_index(root)
    if required_for is not None and (doc is None or doc.get("params") != edge_key(required_for)):
        message = "ICP overlaps have not been computed" if doc is None else "ICP settings have changed"
        raise CalculationRefused(f"{message}. Run Compute overlaps.")
    if doc is None:
        return None
    scans = scans if scans is not None else load_scans(root)
    ids = {s.id for s in scans.enabled()} if scans is not None else set()
    out = _records_for_index(root, doc, ids)
    if required_for is not None:
        positions = scans.position_representatives()
        needed = ids - set(exclude_scans)
        pairs = {frozenset((source, target)) for source, target in itertools.combinations(sorted(needed), 2)
                 if positions[source] != positions[target]}
        loaded = {frozenset(pair) for pair, record in out.records.items() if record.message != "cached result missing"}
        if pairs - loaded:
            raise CalculationRefused("ICP overlaps are incomplete. Run Compute overlaps.")
    return out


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


def overlap_settings_changed(root: str | Path, params: RegistrationParams) -> bool:
    """Tell whether saved ICP overlaps were computed with different settings."""
    index = read_index(Path(root))
    return index is not None and index.get("params") != edge_key(params)


@lru_cache(maxsize=_BROWSER_CACHE_ENTRIES)
def _browser_records(root: Path, ids: frozenset[str], contents: bytes) -> EdgeSet | None:
    try:
        index = load_payload(edges_dir(root) / "index.json", EDGES, contents=contents)
    except (OSError, ValueError):
        return None
    return _records_for_index(root, index, ids)


def _records_for_index(root: Path, doc: dict, ids: set[str] | frozenset[str]) -> EdgeSet:
    out = EdgeSet(centers={k: np.asarray(v, float) for k, v in doc.get("centers", {}).items() if k in ids})
    for p in doc.get("pairs", []):
        a, b = p["source"], p["target"]
        if a not in ids or b not in ids:
            continue
        rec = EdgeRecord(a, b, p["status"], int(p.get("overlap_points", 0)), p.get("message", ""))
        if rec.status == "ok":
            try:
                rec.result = _load_result(edges_dir(root) / _pair_file(a, b))
            except (OSError, KeyError, ValueError, BadZipFile):
                rec.status, rec.message = "failed", "cached result missing"
        out.records[(a, b)] = rec
    return out


def compute_edges(
    root: str | Path,
    params: RegistrationParams | None = None,
    *,
    force: bool = False,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> EdgeSet:
    """ICP over every pair of enabled scans that overlaps.

    Pairs follow the ``scans.json`` order (earlier scan = source). Cached
    pairs are reused unless ``force``; the index is written after each pair,
    so a cancelled run keeps what it finished.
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
        return _compute_edges(root, params, force=force, progress=progress, cancelled=cancelled)
    finally:
        writer.release()


def _compute_edges(root, params, *, force, progress, cancelled):
    params = params or RegistrationParams()
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    enabled = scans.enabled()
    fps = {s.id: scan_cloud_identity(root, s) for s in enabled}
    key = edge_key(params)

    by_id = {s.id: s for s in enabled}
    reuse = reusable_edges(None if force else read_index(root), fps, key, root, by_id)
    old_pairs, old_centers = reuse.pairs, reuse.centers
    cached = load_edges(root, scans) if old_pairs else None

    pairs = list(itertools.combinations([s.id for s in enabled], 2))
    reusable = {} if cached is None else {
        pair: record for pair, record in cached.records.items()
        if pair in old_pairs and (old_pairs[pair]["status"] != "ok" or record.result is not None)
    }
    todo = [pair for pair in pairs if pair not in reusable]
    clouds: dict[str, np.ndarray] = {}

    def cloud(sid: str) -> np.ndarray:
        if sid not in clouds:
            if progress:
                progress(f"reading {sid}", done / max(len(todo), 1))
            clouds[sid] = _thinned_cloud(root, by_id[sid], params.voxel_mm, fps[sid])
        return clouds[sid]

    out = EdgeSet()
    done = 0
    for sid in fps:
        if sid in old_centers:
            out.centers[sid] = np.asarray(old_centers[sid], float)
        else:
            out.centers[sid] = cloud(sid).mean(axis=0)
    out.records.update((pair, reusable[pair]) for pair in pairs if pair in reusable)

    folder = edges_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    with project_writer(root):
        _write_index(root, out, fps, key)
    for source, target in todo:
        if cancelled is not None and cancelled():
            break
        if progress:
            progress(f"ICP {source} → {target}", done / len(todo))
        record = _compute_pair(source, target, cloud(source), cloud(target), params)
        with project_writer(root):
            if record.result is not None:
                _save_result(folder / _pair_file(source, target), record.result)
            out.records[(source, target)] = record
            _write_index(root, out, fps, key)
        done += 1
    _prepare_review_blocks(root, by_id, out, progress, cancelled)
    if progress:
        progress("edges done", 1.0)
    return out


def _compute_pair(source, target, source_points, target_points, params):
    overlap = estimate_overlap(source_points, target_points, params.overlap_mm)
    if overlap >= params.min_overlap_points:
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


def _prepare_review_blocks(root, scans, edges, progress, cancelled):
    # Load the block-cache builder only when preparing point blocks for Review.
    from cloudet.data.block_cache import build_blocks, load_blocks

    needed = {scan for pair, edge in edges.records.items() if edge.result is not None for scan in pair}
    for scan_id, scan in scans.items():
        if cancelled is not None and cancelled():
            return
        if scan_id not in needed:
            continue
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


def _write_index(root: Path, edges: EdgeSet, fps: dict, key: dict) -> None:
    pairs = []
    for rec in edges.records.values():
        d = {"source": rec.source, "target": rec.target, "status": rec.status, "overlap_points": rec.overlap_points}
        if rec.message:
            d["message"] = rec.message
        if rec.result is not None:
            r = rec.result
            d.update(
                n_inliers=r.n_inliers,
                n_blocks=r.n_blocks,
                rmse_mm=round(r.rmse_mm, 6),
                fitness=round(r.fitness, 6),
            )
        pairs.append(d)
    store_payload(
        edges_dir(root) / "index.json", EDGES,
        {
            "version": EDGES.version,
            "units": "mm",
            "params": key,
            "generation": uuid4().hex,
            "scans": fps,
            "centers": {k: [float(x) for x in v] for k, v in edges.centers.items()},
            "pairs": pairs,
        },
        root=root,
    )
