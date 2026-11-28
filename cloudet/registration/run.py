"""Register the scans of a multi-scan project: ICP edges, then the joint adjustment.

GUI-independent (the Registration panel and ``cloudet register`` call these).
Settings: :class:`cloudet.project.store.RegistrationParams`. Files::

    <root>/registration/
      markers.json           marker observations (input)
      edges/index.json       every pair tried: status, statistics, cache key
      edges/<a>__<b>.npz     ICP result of a pair (information without δ)
      transforms.json        per-scan transforms and the adjustment report
      covariance.npz         posterior covariance of that adjustment
      transforms_<name>.json, covariance_<name>.npz   an adjustment kept for comparison
      previous/              the adjustment before the last Adjust (one generation; Restore swaps)
    <root>/scans/<id>/cache/register_*.npy   thinned cloud used by ICP

:func:`compute_edges` reuses a cached pair while both clouds (path, size,
modification time) and the ICP settings are unchanged; δ and the acceptance
gates are applied by :func:`adjust_project`, so changing them does not rerun
ICP. Transforms map exported coordinates into the common frame:
``x_registered = T @ x_exported``.
"""

from __future__ import annotations

import itertools
import os
import shutil
import uuid
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from cloudet.core.plyio import read_ply_xyz
from cloudet.project.store import RegistrationParams
from cloudet.registration._jsonio import read_json, write_json_atomic
from cloudet.registration.adjust import Adjustment, UndeterminedScans, adjust, edge_prediction_test
from cloudet.registration.icp import IcpResult, pair_icp
from cloudet.registration.markers import MarkerSet, load_markers
from cloudet.registration.edge_cache import reusable_edges, same_cloud, scan_cloud_identity
from cloudet.registration.scans import Scan, ScanSet, load_scans, resolve_cloud_path
from cloudet.registration.stickers import STICKER_CLASS

__all__ = [
    "EdgeRecord",
    "accepted_edges",
    "EdgeSet",
    "RegistrationResult",
    "UndeterminedScans",
    "AdjustmentInputs",
    "adjust_project",
    "adjustment_inputs",
    "edge_pairs_in_use",
    "in_use",
    "pending_previous",
    "recover_previous",
    "has_previous",
    "load_previous",
    "kinds_text",
    "observation_kinds",
    "restore_previous",
    "compute_edges",
    "edges_dir",
    "estimate_overlap",
    "held_classes",
    "load_edges",
    "load_registration",
    "load_transforms",
    "registration_dir",
    "transforms_path",
    "voxel_downsample",
    "with_sticker_sigmas",
]

EDGES_VERSION = 1
TRANSFORMS_VERSION = 1
STICKER_CLASS_KEY = "markers:sticker"

# Settings that change the ICP result (a cached pair is reused only if equal).
EDGE_KEYS = ("voxel_mm", "overlap_mm", "min_overlap_points", "block_mm", "max_iterations")

# Every n-th source point probes the target in the overlap estimate.
_PROBE_STEP = 20

Progress = Callable[[str, float], None]


def registration_dir(root: str | Path) -> Path:
    return Path(root) / "registration"


def edges_dir(root: str | Path) -> Path:
    return registration_dir(root) / "edges"


def _suffix(name: str) -> str:
    if name and not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"adjustment name {name!r}: use letters, digits, - and _")
    return f"_{name}" if name else ""


def transforms_path(root: str | Path, name: str = "") -> Path:
    """``transforms.json``, or ``transforms_<name>.json`` of a kept adjustment."""
    return registration_dir(root) / f"transforms{_suffix(name)}.json"


def covariance_path(root: str | Path, name: str = "") -> Path:
    return registration_dir(root) / f"covariance{_suffix(name)}.npz"


def perfect_photogrammetry_path(root: str | Path, name: str = "") -> Path:
    """The pose covariance of the same adjustment with a perfect photogrammetry (saved with it when it
    uses photogrammetry; the photogrammetry share of an uncertainty is the difference)."""
    return registration_dir(root) / f"covariance_perfect_photogrammetry{_suffix(name)}.npz"


# ---------------------------------------------------------------- edges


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
        raise ValueError(f"cloud too large for {cell} mm cells")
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
    cache = root / "scans" / scan.id / "cache"
    stem = f"register_v{voxel_mm:g}"
    npy, meta = cache / f"{stem}.npy", cache / f"{stem}.json"
    if npy.is_file() and meta.is_file():
        try:
            if same_cloud(read_json(meta), fp, root, scan):
                return np.load(npy)
        except (OSError, ValueError):
            pass
    xyz = voxel_downsample(read_ply_xyz(resolve_cloud_path(root, scan)), voxel_mm)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(npy.name + ".tmp.npy")
    np.save(tmp, xyz)
    os.replace(tmp, npy)
    write_json_atomic(meta, fp)
    return xyz


def _pair_file(source: str, target: str) -> str:
    return f"{source}__{target}.npz"


def _save_result(path: Path, r: IcpResult) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(
        tmp,
        transform=r.transform,
        information=r.information,
        information_origin=np.asarray(r.information_origin),
        shape_information=np.zeros((6, 6)) if r.shape_information is None else r.shape_information,
        stats=np.array([r.n_correspondences, r.n_inliers, r.n_information, r.n_blocks]),
        noise=np.array([r.rmse_mm, r.sigma_mm, r.fitness]),
    )
    os.replace(tmp, path)


def _load_result(path: Path) -> IcpResult:
    with np.load(path) as z:
        nc, ni, nn, nb = (int(v) for v in z["stats"])
        rmse, sigma, fitness = (float(v) for v in z["noise"])
        return IcpResult(
            transform=z["transform"],
            information=z["information"],
            information_origin=tuple(float(v) for v in z["information_origin"]),
            n_correspondences=nc,
            n_inliers=ni,
            n_information=nn,
            rmse_mm=rmse,
            sigma_mm=sigma,
            fitness=fitness,
            n_blocks=nb,
            shape_information=z["shape_information"],
        )


def _edge_key(params: RegistrationParams) -> dict:
    return {k: getattr(params, k) for k in EDGE_KEYS}


def _read_index(root: Path) -> dict | None:
    path = edges_dir(root) / "index.json"
    if not path.is_file():
        return None
    try:
        doc = read_json(path)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("version") == EDGES_VERSION else None


def load_edges(root: str | Path, scans: ScanSet | None = None) -> EdgeSet | None:
    """Cached edges between enabled scans (no validity check), or ``None``."""
    root = Path(root)
    doc = _read_index(root)
    if doc is None:
        return None
    scans = scans if scans is not None else load_scans(root)
    ids = {s.id for s in scans.enabled()} if scans is not None else set()
    out = EdgeSet(centers={k: np.asarray(v, float) for k, v in doc.get("centers", {}).items() if k in ids})
    for p in doc.get("pairs", []):
        a, b = p["source"], p["target"]
        if a not in ids or b not in ids:
            continue
        rec = EdgeRecord(a, b, p["status"], int(p.get("overlap_points", 0)), p.get("message", ""))
        if rec.status == "ok":
            try:
                rec.result = _load_result(edges_dir(root) / _pair_file(a, b))
            except (OSError, KeyError, ValueError):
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
    params = params or RegistrationParams()
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    enabled = scans.enabled()
    fps = {s.id: scan_cloud_identity(root, s) for s in enabled}
    key = _edge_key(params)

    by_id = {s.id: s for s in enabled}
    reuse = reusable_edges(None if force else _read_index(root), fps, key, root, by_id)
    old_pairs, old_centers, todo = reuse.pairs, reuse.centers, reuse.todo
    cached = load_edges(root, scans) if old_pairs else None

    pairs = list(itertools.combinations([s.id for s in enabled], 2))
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
    for p in pairs:
        if p in old_pairs and cached is not None and p in cached.records:
            out.records[p] = cached.records[p]

    edir = edges_dir(root)
    edir.mkdir(parents=True, exist_ok=True)
    _write_index(root, out, fps, key)
    for a, b in todo:
        if cancelled is not None and cancelled():
            break
        if progress:
            progress(f"ICP {a} → {b}", done / len(todo))
        src, tgt = cloud(a), cloud(b)
        n_ov = estimate_overlap(src, tgt, params.overlap_mm)
        rec = EdgeRecord(a, b, "no_overlap", n_ov)
        if n_ov >= params.min_overlap_points:
            try:
                res = pair_icp(
                    src,
                    tgt,
                    max_distance_mm=params.overlap_mm,
                    block_mm=params.block_mm,
                    max_iterations=params.max_iterations,
                )
            except ValueError as e:
                rec.status, rec.message = "failed", str(e)
            else:
                rec.status, rec.result = "ok", res
                _save_result(edir / _pair_file(a, b), res)
        out.records[(a, b)] = rec
        _write_index(root, out, fps, key)
        done += 1
    if progress:
        progress("edges done", 1.0)
    return out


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
    write_json_atomic(
        edges_dir(root) / "index.json",
        {
            "version": EDGES_VERSION,
            "units": "mm",
            "params": key,
            "scans": fps,
            "centers": {k: [float(x) for x in v] for k, v in edges.centers.items()},
            "pairs": pairs,
        },
    )


# ---------------------------------------------------------------- adjustment


@dataclass
class RegistrationResult:
    """Adjustment plus which edges were used (``edge_status[(a, b)] = (used, reason)``) and the scans
    left out of it (``excluded``: their positions are not determined by this adjustment)."""

    adjustment: Adjustment
    params: RegistrationParams
    edge_status: dict[tuple[str, str], tuple[bool, str]]
    excluded: tuple[str, ...] = ()


# The kinds of observation, in the order shown: (key, params field, label).
OBSERVATION_KINDS = (
    ("cones", "use_cones", "cones"),
    ("stickers", "use_stickers", "stickers"),
    ("edges", "use_edges", "ICP edges"),
    ("photogrammetry", "use_photogrammetry", "photogrammetry"),
)


def observation_kinds(params: RegistrationParams) -> dict[str, bool]:
    """``{kind: used}`` of the settings (keys of :data:`OBSERVATION_KINDS`)."""
    return {key: bool(getattr(params, name)) for key, name, _ in OBSERVATION_KINDS}


def kinds_text(doc: dict) -> str:
    """The kinds of observation an adjustment document used, as words ("cones, stickers, ICP edges")."""
    used = doc.get("used_observations")
    if used is None:
        return "all kinds"
    names = [label for key, _, label in OBSERVATION_KINDS if used.get(key)]
    text = ", ".join(names) if names else "nothing"
    if used.get("photogrammetry") and not used.get("stickers"):
        text += " (the photogrammetry has no stickers to hold on to)"
    return text


def _markers_in_use(markers: MarkerSet | None, params: RegistrationParams) -> MarkerSet | None:
    """``markers`` with only the kinds the settings use (stickers / everything else = cones)."""
    if markers is None or (params.use_cones and params.use_stickers):
        return markers
    keep = [o for o in markers.observations
            if (params.use_stickers if o.kind == STICKER_CLASS else params.use_cones)]
    return replace(markers, observations=keep)


def accepted_edges(edges: EdgeSet | None, params: RegistrationParams) -> tuple[list, dict]:
    """The adjustment's edges from the accepted pairwise results (with the
    surface-correlated ``long_sigma_mm`` in their information), and
    ``{pair: (accepted, why)}`` for every pair."""
    status: dict[tuple[str, str], tuple[bool, str]] = {}
    use = []
    for p, rec in (edges.records.items() if edges else ()):
        ok, why = rec.acceptance(params)
        status[p] = (ok, why)
        if ok:
            r = rec.result
            info = r.with_long_sigma(params.long_sigma_mm) if params.long_sigma_mm > 0 else None
            use.append(r.to_edge(rec.source, rec.target, information=info))
    return use, status


PHOTO_REFERENCE = "photogrammetry"


def reference_text(doc_or_reference) -> str:
    """The reference frame in words: of an adjustment document (its ``reference``) or a settings value."""
    if isinstance(doc_or_reference, dict):
        ref = doc_or_reference.get("reference") or {}
        if ref.get("kind") == PHOTO_REFERENCE:
            return "the photogrammetry frame"
        fixed = ref.get("scan") or next((s for s, d in (doc_or_reference.get("scans") or {}).items()
                                         if d.get("fixed")), None)
        return f"{fixed} fixed" if fixed else "?"
    if doc_or_reference == PHOTO_REFERENCE:
        return "the photogrammetry frame"
    return f"{doc_or_reference} fixed" if doc_or_reference else "the scan scans.json marks fixed"


def photogrammetry_reference_problem(root: str | Path, params: RegistrationParams) -> str:
    """Why the photogrammetry frame cannot be the reference with these settings ("" when it can)."""
    from cloudet.registration.photogrammetry import load_matches, load_photogrammetry

    if not params.use_photogrammetry:
        return "the photogrammetry is not used (Use)"
    if not params.use_stickers:
        return "the stickers are not used (Use): the photogrammetry is tied to the scans through them"
    try:
        points, matches = load_photogrammetry(root), load_matches(root)
    except (OSError, ValueError) as e:
        return f"the photogrammetry cannot be read ({e})"
    if points is None:
        return "no photogrammetry points (Import CSV…)"
    if matches is None or len(matches.used_pairs()) < 3:
        return "fewer than 3 photogrammetry points matched to stickers (Match)"
    if not params.photogrammetry_fixed_scale:
        return "its scale is not held (Hold scale): a frame needs the scans' scale"
    return ""


def _resolve_reference(scans: ScanSet, reference: str) -> ScanSet:
    """The scans with only the reference scan fixed (``reference`` a scan id; "" keeps scans.json's)."""
    if not reference or reference == PHOTO_REFERENCE:
        return scans
    s = scans.get(reference) if reference in {x.id for x in scans.scans} else None
    if s is None:
        raise ValueError(f"reference {reference!r}: no such scan")
    if not s.enabled:
        raise ValueError(f"reference {reference}: the scan is disabled")
    return ScanSet([replace(x, fixed=x.id == reference) for x in scans.scans])


def _photo_initial(root: Path, scans: ScanSet, photo, anchor: str | None):
    """``photo`` starting (or, in the photogrammetry frame, held) at the similarity photogrammetry →
    the anchor scan's exported frame: the one the adjustment in use estimated, carried by the
    inverse of the anchor's transform (the matching's when that adjustment has none)."""
    from cloudet.registration.photogrammetry import Similarity

    try:
        doc = load_registration(root)
    except (OSError, ValueError):
        doc = None
    S = photo.initial  # the matching's: photogrammetry → the frame of the adjustment it was matched in
    sim = ((doc or {}).get("photogrammetry") or {}).get("similarity")
    from cloudet.registration.photogrammetry import matches_path

    try:  # matched since the adjustment in use (another CSV, other pairs): the matching's is the newer
        newer = matches_path(root).stat().st_mtime_ns > transforms_path(root).stat().st_mtime_ns
    except OSError:
        newer = False
    if sim and not newer:
        S = Similarity(np.asarray(sim["rotation"], float), np.asarray(sim["translation"], float), float(sim["scale"]))
    T = ((doc or {}).get("transforms") or {}).get(anchor)
    if T is not None:
        K = np.linalg.inv(np.asarray(T, dtype=np.float64))
        S = Similarity(K[:3, :3] @ S.rotation, K[:3, :3] @ S.translation + K[:3, 3], S.scale)
    return replace(photo, initial=S)


@dataclass
class AdjustmentInputs:
    """What an adjustment is computed from: the one choice of observations (the kinds the settings
    use, the scans left out, the accepted edges) and the reference, shared by Adjust and every
    re-adjustment."""

    scans: ScanSet
    markers: MarkerSet | None
    edges: list
    centers: dict | None
    photogrammetry: object | None
    edge_status: dict
    excluded: tuple[str, ...]
    photogrammetry_datum: bool = False

    def adjust(self, params: RegistrationParams, **overrides) -> Adjustment:
        kw = dict(centers=self.centers, variance_components=params.variance_components,
                  fixed_variance=held_classes(params), photogrammetry=self.photogrammetry,
                  photogrammetry_datum=self.photogrammetry_datum)
        kw.update(overrides)
        return adjust(self.scans, self.markers, self.edges, **kw)


def adjustment_inputs(root: str | Path, params: RegistrationParams, edges: EdgeSet | None = None, *,
                      exclude=()) -> AdjustmentInputs:
    """The adjustment's inputs from the project: the kinds of observation ``params`` uses, the
    accepted edges (``edges`` defaults to the cached ones), without the scans in ``exclude``."""
    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    datum = params.reference == PHOTO_REFERENCE
    if datum:
        why = photogrammetry_reference_problem(root, params)
        if why:
            raise ValueError(f"the photogrammetry frame cannot be the reference: {why}")
    scans = _resolve_reference(scans, params.reference)
    anchor = next((s.id for s in scans.enabled() if s.fixed), None) or next((s.id for s in scans.enabled()), None)
    excluded = tuple(s.id for s in scans.enabled() if s.id in set(exclude))
    if excluded:
        if not datum and any(s.fixed for s in scans.enabled() if s.id in excluded):
            raise ValueError("the reference (fixed) scan cannot be left out")
        scans = ScanSet([replace(s, enabled=False) if s.id in excluded else s for s in scans.scans])
    markers = load_markers(root)
    edges = edges if edges is not None else (load_edges(root, scans) or EdgeSet())
    use, status = accepted_edges(edges, params)
    if not params.use_edges:
        use = []
        status = {p: (False, "edges not used") if ok else (ok, why) for p, (ok, why) in status.items()}
    if excluded:
        use = [e for e in use if e.source not in excluded and e.target not in excluded]
        status = {p: (False, "scan left out") if ok and set(p) & set(excluded) else (ok, why)
                  for p, (ok, why) in status.items()}
    photo = None
    if params.use_stickers:  # it is tied to the scans through the stickers only
        from cloudet.registration.photogrammetry import photogrammetry_observations

        photo = photogrammetry_observations(root, params, markers)  # its pairs checked against every sticker
        if photo is not None:
            photo = _photo_initial(root, scans, photo, anchor)
    return AdjustmentInputs(scans, _markers_in_use(with_sticker_sigmas(markers, params), params), use,
                            edges.centers or None, photo, status, excluded, datum)


def in_use(root: str | Path, params: RegistrationParams) -> tuple[RegistrationParams, tuple[str, ...]]:
    """The settings and the scans left out of the adjustment in use (``transforms.json``), for the
    computations that adjust it again; ``params`` where it records none."""
    try:
        doc = load_registration(root)
    except (OSError, ValueError):
        doc = None
    if not doc:
        return params, ()
    names = {f.name for f in fields(RegistrationParams)}
    saved = {k: v for k, v in (doc.get("params") or {}).items() if k in names}
    for _key, name, _label in OBSERVATION_KINDS[:3]:  # adjusted before the kinds were a choice: all used
        saved.setdefault(name, True)
    if "reference" not in saved:  # adjusted before the reference was a choice: the scan it held fixed
        saved["reference"] = next((s for s, d in (doc.get("scans") or {}).items() if d.get("fixed")), "")
    return replace(params, **saved), tuple(doc.get("excluded_scans") or ())


def edge_pairs_in_use(root: str | Path, params: RegistrationParams) -> set[frozenset]:
    """The scan pairs whose ICP edge the adjustment in use used (its ``transforms.json`` says;
    without one, those ``params`` would accept)."""
    try:
        doc = load_registration(root)
    except (OSError, ValueError):
        doc = None
    if doc and "edges" in doc:
        return {frozenset((e["source"], e["target"])) for e in doc["edges"] if e.get("used")}
    return {frozenset((e.source, e.target)) for e in adjustment_inputs(root, params).edges}


def adjust_project(
    root: str | Path,
    params: RegistrationParams | None = None,
    edges: EdgeSet | None = None,
    *,
    save: bool = True,
    exclude: tuple[str, ...] | list[str] = (),
) -> RegistrationResult:
    """Joint adjustment of the enabled scans from the kinds of observation the settings use
    (cones, stickers, accepted edges, photogrammetry; :func:`adjustment_inputs`).

    ``edges`` defaults to the cached ones (none: markers only). ``exclude``: scans left out of
    this adjustment (they get no transform). Raises :class:`UndeterminedScans` when the
    observations leave some scans undetermined: the caller may adjust again without them. With
    ``save`` the adjustment in use is kept in ``previous/`` and the new one is written
    (``transforms.json`` and ``covariance.npz``); a save that fails is undone at once.
    """
    root = Path(root)
    params = params or RegistrationParams()
    inp = adjustment_inputs(root, params, edges, exclude=exclude)
    out = RegistrationResult(inp.adjust(params), params, inp.edge_status, inp.excluded)
    if save:
        recover_previous(root)
        try:
            staged = _stage_current(root)
            save_registration(root, out)
            if staged:
                _commit_previous(root)
        except BaseException:
            _undo(root)
            raise
    return out


# ---------------------------------------------------------------- the previous adjustment
#
# previous/ holds a copy of the adjustment that was in use before the last Adjust (or Restore).
# Every step leaves the adjustment in use whole: a copy of it is staged in previous.new/, each file
# synced, then complete.json (written last, synced) names each file's SHA-256; then the new one is
# written as always (covariance files first, transforms.json last); then previous.new/ replaces
# previous/. A copy is used only when its files match complete.json; whether the set in use was
# replaced is told by its transforms.json's content, not by an id it may lack. recover_previous
# finishes or undoes a sequence cut short; a failure undoes it at once.

_SET = ("transforms.json", "covariance.npz", "covariance_perfect_photogrammetry.npz")
_COMPLETE = "complete.json"


def previous_dir(root: str | Path) -> Path:
    return registration_dir(root) / "previous"


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sync(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _copy_synced(src: Path, dst: Path) -> None:
    """``src`` to ``dst`` with its modification time (the stale check compares it), on the disk."""
    shutil.copy2(src, dst)
    _sync(dst)


def _verified(d: Path) -> dict | None:
    """``{file: sha256}`` of the set in ``d`` when complete.json names a transforms.json and every
    file it names is there with that content; else None."""
    try:
        files = read_json(d / _COMPLETE)["files"]
        if "transforms.json" not in files:
            return None
        for name, digest in files.items():
            if name not in _SET or _sha256(d / name) != digest:
                return None
        return files
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _stage_current(root: Path) -> bool:
    """Copy the adjustment in use into previous.new/ (False: there is none)."""
    reg = registration_dir(root)
    if not (reg / "transforms.json").is_file():
        return False
    new = reg / "previous.new"
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir()
    files = {}
    for name in _SET:
        if (reg / name).is_file():
            _copy_synced(reg / name, new / name)
            files[name] = _sha256(new / name)
    write_json_atomic(new / _COMPLETE, {"files": files})
    _sync(new / _COMPLETE)
    return True


def _commit_previous(root: Path) -> None:
    reg = registration_dir(root)
    new, prev, old = reg / "previous.new", reg / "previous", reg / "previous.old"
    shutil.rmtree(old, ignore_errors=True)
    if prev.exists():
        os.rename(prev, old)
    os.rename(new, prev)
    shutil.rmtree(old, ignore_errors=True)


def _install(src: Path, reg: Path, files: dict) -> None:
    """Make the verified set in ``src`` the one in use (covariance files first, transforms.json last:
    readers refuse a mix until then)."""
    for name in _SET[1:] + _SET[:1]:
        target = reg / name
        if name in files:
            tmp = target.with_name(target.name + ".tmp")
            _copy_synced(src / name, tmp)
            os.replace(tmp, target)
        else:
            target.unlink(missing_ok=True)


def pending_previous(root: str | Path) -> bool:
    """Whether a keep / restore was cut short (recover_previous has something to do)."""
    reg = registration_dir(root)
    return (reg / "previous.new").exists() or (reg / "previous.old").exists()


def recover_previous(root: str | Path) -> None:
    """Finish or undo a keep / restore cut short (before the next one, after a failure, and when the
    dock opens the project)."""
    reg = registration_dir(Path(root))
    new, prev, old = reg / "previous.new", reg / "previous", reg / "previous.old"
    if old.exists():
        if prev.exists():
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.rename(old, prev)  # cut between the two renames
    if not new.exists():
        return
    files = _verified(new)
    if files is None:
        shutil.rmtree(new, ignore_errors=True)  # staging cut short: nothing after it ran; the set in use stands
        return
    cur = reg / "transforms.json"
    if cur.is_file() and _sha256(cur) == files["transforms.json"]:
        _install(new, reg, files)  # its replacement was cut short: put back the files it may have mixed
        shutil.rmtree(new, ignore_errors=True)
    else:
        _commit_previous(Path(root))  # the replacement was written: the staged copy is the previous one


_recover_previous = recover_previous  # the name the tests and older callers use


def _undo(root: Path) -> None:
    """After a failed keep / restore: back to a whole set at once (best effort; the next one retries)."""
    try:
        recover_previous(root)
    except Exception:  # noqa: BLE001 - the first error is the one raised
        pass


def has_previous(root: str | Path) -> bool:
    return (previous_dir(root) / "transforms.json").is_file()


def load_previous(root: str | Path) -> dict | None:
    """The previous adjustment's ``transforms.json`` document, or ``None`` when there is none.
    Raises ValueError when it is there but damaged (its files do not match its record)."""
    d = previous_dir(root)
    if not (d / "transforms.json").is_file():
        return None
    if _verified(d) is None:
        raise ValueError("the previous adjustment is damaged (its files do not match their record)")
    return read_json(d / "transforms.json")


def restore_previous(root: str | Path) -> dict:
    """Swap the adjustment in use and the previous one (the one replaced is kept as previous).
    Returns the restored document. A failure is undone at once."""
    root = Path(root)
    reg = registration_dir(root)
    recover_previous(root)
    prev = previous_dir(root)
    if not (prev / "transforms.json").is_file():
        raise ValueError("there is no previous adjustment")
    files = _verified(prev)
    if files is None:
        raise ValueError("the previous adjustment is damaged (its files do not match their record); "
                         "nothing was changed")
    try:
        staged = _stage_current(root)
        _install(prev, reg, files)
        if staged:
            _commit_previous(root)
        else:
            shutil.rmtree(prev, ignore_errors=True)
    except BaseException:
        _undo(root)
        raise
    return load_registration(root)


def with_sticker_sigmas(markers: MarkerSet | None, params: RegistrationParams) -> MarkerSet | None:
    """``markers`` with the settings' sticker noise (along the normal, in the
    face) on every sticker that has a normal: the settings are the one source
    of it (markers.json does not keep it for stickers)."""
    if markers is None:
        return None
    sn, st = float(params.sticker_sigma_normal_mm), float(params.sticker_sigma_tangent_mm)
    return replace(markers, observations=[
        replace(o, sigma_n_mm=sn, sigma_t_mm=st)
        if o.kind == STICKER_CLASS and o.normal is not None else o
        for o in markers.observations
    ])


def held_classes(params: RegistrationParams) -> tuple[str, ...]:
    """Variance classes that estimation leaves as given (both parts held:
    the whole sticker class, stickers without a normal too)."""
    if not params.variance_components:
        return ()
    photo = ("photogrammetry",) if params.hold_photogrammetry else ()
    if params.hold_sticker_normal and params.hold_sticker_tangent:
        return (STICKER_CLASS_KEY,) + photo
    return tuple(f"{STICKER_CLASS_KEY}:{part}" for part, held in
                 (("normal", params.hold_sticker_normal), ("tangent", params.hold_sticker_tangent)) if held) + photo


def _vec(v, nd: int = 6) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(v).ravel()]


def _test(t) -> dict | None:
    """A leave-one-out test (:class:`cloudet.registration.adjust.OutlierTest`) as saved."""
    if t is None:
        return None
    return {"chi2": round(float(t.chi2), 4), "dof": int(t.dof), "p": float(f"{t.p:.4g}"), "level": t.level}


def _observation(o) -> dict:
    d = {
        "scan": o.scan,
        "marker": o.marker,
        "kind": o.kind,
        "residual_mm": _vec(o.residual_mm, 5),
        "sigma_mm": float(o.sigma_mm),
        "normalized": round(o.normalized, 3),
        "test": _test(o.test),
    }
    if o.sigma_normal_mm is not None:
        d.update(
            normal=_vec(o.normal, 6),
            sigma_normal_mm=float(o.sigma_normal_mm),
            sigma_tangent_mm=float(o.sigma_tangent_mm),
            residual_normal_mm=round(float(o.residual_normal_mm), 5),
            residual_tangent_mm=round(float(o.residual_tangent_mm), 5),
        )
    return d


def _photogrammetry(ph) -> dict:
    S = ph.similarity
    return {
        "similarity": {"rotation": [_vec(row, 12) for row in S.rotation], "translation": _vec(S.translation, 6),
                       "scale": round(float(S.scale), 12)},
        "centroid": _vec(ph.centroid, 6),
        "std": {"rotation_urad": round(ph.rotation_std_rad * 1e6, 3),
                "translation_mm": round(ph.translation_std_mm, 6),
                "scale_ppm": None if ph.scale_std is None else round(ph.scale_std * 1e6, 3)},
        "unused": list(ph.unused),
        "points": [
            {"name": r.name, "marker": r.marker, "residual_mm": _vec(r.residual_mm, 5),
             "residual_normal_mm": None if r.normal is None else round(r.residual_normal_mm, 5),
             "residual_tangent_mm": None if r.normal is None else round(r.residual_tangent_mm, 5),
             "normalized": round(r.normalized, 3), "sigma_mm": round(float(np.sqrt(np.trace(r.covariance) / 3)), 6),
             "test": _test(r.test)}
            for r in ph.residuals
        ],
    }


def save_registration(root: str | Path, res: RegistrationResult, *, name: str = "") -> Path:
    """Write ``transforms.json`` and ``covariance.npz`` (``name``: the
    ``_<name>`` pair kept for comparison; the registration in use is unchanged)."""
    root = Path(root)
    a = res.adjustment
    used = {(e.source, e.target): e for e in a.edges}
    doc = {
        "version": TRANSFORMS_VERSION,
        "units": "mm",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": asdict(res.params),
        "origin": _vec(a.origin),
        "converged": bool(a.converged),
        "iterations": int(a.iterations),
        "sigma0_sq": float(a.sigma0_sq),
        "used_observations": observation_kinds(res.params),
        "excluded_scans": list(res.excluded),
        "reference": ({"kind": PHOTO_REFERENCE} if res.params.reference == PHOTO_REFERENCE else
                      {"kind": "scan", "scan": next((s for s, d in a.scans.items() if d.fixed), None)}),
        "transforms": {sid: [_vec(row, 9) for row in T] for sid, T in a.transforms.items()},
        "scans": {
            sid: {
                "fixed": bool(d.fixed),
                "hops": int(d.hops),
                "center": _vec(d.center, 3),
                "displacement_mm": _vec(d.displacement, 4),
                "rotation_urad": round(float(d.rotation_rad) * 1e6, 2),
                "translation_std_max_mm": round(float(d.translation_std_max_mm), 5),
                "translation_weak_direction": _vec(d.translation_weak_direction, 3),
                "rotation_std_max_urad": round(float(d.rotation_std_max_rad) * 1e6, 3),
            }
            for sid, d in a.scans.items()
        },
        "classes": {
            k: {f: (round(float(v), 6) if isinstance(v, float) else int(v)) for f, v in asdict(c).items()}
            for k, c in a.classes.items()
        },
        "edges": [
            {
                "source": p[0],
                "target": p[1],
                "used": ok,
                **({"reason": why} if why else {}),
                **({"chi2": round(float(used[p].chi2), 4), "dof": int(used[p].dof),
                    "test": _test(used[p].test)} if p in used else {}),
            }
            for p, (ok, why) in res.edge_status.items()
        ],
        "observations": [_observation(o) for o in a.observations],
        "markers": {m: _vec(x, 5) for m, x in a.markers.items()},  # the estimated positions (common frame)
    }
    if a.photogrammetry is not None:
        doc["photogrammetry"] = (_photogrammetry(a.photogrammetry) if a.photogrammetry.covariance.size
                                 else {"unused": list(a.photogrammetry.unused), "points": []})
    # The covariance files first, transforms.json last: it commits them (one adjustment id in all;
    # readers across files refuse a mix left by a save cut short).
    from cloudet.registration.photo_share import perfect_photogrammetry_covariance

    doc["adjustment_id"] = uuid.uuid4().hex
    cov = covariance_path(root, name)
    tmp = cov.with_name(cov.name + ".tmp.npz")
    np.savez(
        tmp,
        covariance=a.covariance,
        origin=a.origin,
        scan_ids=np.array(list(a.scan_columns), dtype=str),
        scan_columns=np.array(list(a.scan_columns.values()), dtype=np.int64),
        marker_ids=np.array(list(a.marker_columns), dtype=str),
        marker_columns=np.array(list(a.marker_columns.values()), dtype=np.int64),
        adjustment_id=np.array(doc["adjustment_id"]),
    )
    os.replace(tmp, cov)
    perfect_path = perfect_photogrammetry_path(root, name)
    perfect = perfect_photogrammetry_covariance(a)
    if perfect is None:
        perfect_path.unlink(missing_ok=True)  # it would belong to an earlier registration
    else:
        tmp = perfect_path.with_name(perfect_path.name + ".tmp.npz")
        np.savez(tmp, covariance=perfect, origin=a.origin,
                 scan_ids=np.array(list(a.scan_columns), dtype=str),
                 scan_columns=np.array(list(a.scan_columns.values()), dtype=np.int64),
                 adjustment_id=np.array(doc["adjustment_id"]))
        os.replace(tmp, perfect_path)
    path = write_json_atomic(transforms_path(root, name), doc)
    return path


def load_registration(root: str | Path, name: str = "") -> dict | None:
    """The saved ``transforms.json`` (or ``transforms_<name>.json``) document, or ``None``."""
    path = transforms_path(root, name)
    if not path.is_file():
        return None
    doc = read_json(path)
    if doc.get("version") != TRANSFORMS_VERSION:
        raise ValueError(f"{path}: unsupported version {doc.get('version')}")
    return doc


def load_transforms(root: str | Path) -> dict[str, np.ndarray] | None:
    """``{scan_id: 4×4}`` of the last saved registration, or ``None``."""
    doc = load_registration(root)
    if doc is None:
        return None
    return {sid: np.asarray(T, dtype=np.float64) for sid, T in doc["transforms"].items()}


# ---------------------------------------------------------------- the leave-one-out check (exact)
#
# Adjust saves each observation's test from the update formula (the observation left out with every
# weight kept: instant). The check adjusts again without each observation, variance components
# estimated again (an outlier inflates its kind's variance factor and so hides itself: without it, the
# factor is the others'), and compares the observation with that prediction. Saved in
# leave_one_out.json with the adjustment's id: it belongs to that adjustment only.

LEAVE_ONE_OUT_FILE = "leave_one_out.json"
LEAVE_ONE_OUT_VERSION = 1


def leave_one_out_path(root: str | Path) -> Path:
    return registration_dir(root) / LEAVE_ONE_OUT_FILE


def _prediction_test(b: Adjustment, gap: np.ndarray, J_cols: dict, C_obs: np.ndarray):
    """``gap`` (observation − prediction of adjustment ``b``, made without it) over its predicted
    covariance: ``C_obs`` plus J Q Jᵀ (``J_cols``: {first column: 3×k block})."""
    from scipy.stats import chi2 as chi2_dist

    from cloudet.registration.adjust import OutlierTest

    n = b.covariance.shape[0]
    J = np.zeros((3, n))
    for c, blk in J_cols.items():
        J[:, c : c + blk.shape[1]] += blk
    C = C_obs + J @ b.covariance @ J.T
    x2 = float(gap @ np.linalg.solve(C, gap))
    return OutlierTest(x2, 3, float(chi2_dist.sf(x2, 3)))


def _same_as_saved(a: Adjustment, doc: dict, tol_mm: float = 1e-5) -> None:
    """Raise unless adjusting the inputs on the disk now gives the saved adjustment ``doc``: markers,
    matches or edges changed since (a pair excluded, a marker moved, Match) would be judged under its id."""
    saved = {s: np.asarray(T, dtype=np.float64) for s, T in (doc.get("transforms") or {}).items()}
    why = ""
    if set(saved) != set(a.transforms):
        why = "other scans"
    else:
        for s, T in saved.items():
            c = np.asarray((doc.get("scans") or {}).get(s, {}).get("center") or a.scans[s].center, dtype=np.float64)
            moved = float(np.linalg.norm((a.transforms[s] - T)[:3, :3] @ c + (a.transforms[s] - T)[:3, 3]))
            if moved > tol_mm:
                why = f"{s} moves by {moved * 1e3:.3g} µm"
                break
    if why:
        raise ValueError(f"adjusting again does not give this adjustment ({why}): the markers, photogrammetry "
                         "matches or edges changed since, or an earlier cloudet made it. Adjust again, then Check")


def _photo_block(photo, j: int, S) -> np.ndarray:
    """Point j's covariance in the common frame of an adjustment whose similarity is S (s R C Rᵀ s)."""
    R = np.asarray(S.rotation, dtype=np.float64)
    return S.scale ** 2 * R @ photo.covariance[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] @ R.T


def _block_diagonal(C: np.ndarray) -> bool:
    """Whether a 3N×3N covariance has no correlation between points."""
    off = np.array(C, dtype=np.float64)
    for i in range(off.shape[0] // 3):
        off[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = 0.0
    return not np.any(off)


def _similarity_columns(b: Adjustment) -> int:
    """How many columns the photogrammetry similarity has in ``b`` (0: held, the photogrammetry frame)."""
    return b.covariance.shape[0] - 6 * len(b.scan_columns) - 3 * len(b.marker_columns)


def leave_one_out(root: str | Path, params: RegistrationParams, *,
                  kinds=("photogrammetry", "cones", "stickers", "edges"),
                  progress: Callable[[str, float], None] | None = None,
                  cancelled: Callable[[], bool] | None = None, save: bool = True) -> dict | None:
    """The exact leave-one-out test of every observation of the adjustment in use (its settings and
    scans left out, :func:`in_use`): adjusted again without it, variance components estimated again.
    Returns {"adjustment_id", "photogrammetry": {point: test}, "observations": {"scan/marker": test},
    "edges": {"source/target": test}} (tests as saved: chi2, dof, p, level, "exact": true) and saves it;
    None when cancelled."""
    from dataclasses import replace as dc_replace

    from cloudet.registration.se3 import skew

    root = Path(root)
    doc = load_registration(root)
    if doc is None:
        raise ValueError("no registration to check (Adjust first)")
    used, excluded = in_use(root, params)
    inp = adjustment_inputs(root, used, exclude=excluded)
    full = inp.adjust(used)
    _same_as_saved(full, doc)
    w0 = {k: c.weight_scale for k, c in full.classes.items()}
    start = dict(initial_weights=w0, initial_transforms=full.transforms)  # the same answer, sooner
    testable = {(o.scan, o.marker) for o in full.observations if o.test is not None}
    photo = inp.photogrammetry
    jobs = []
    # with correlated points, leaving one out is not the group test: those keep Adjust's (Baarda's) test
    if ("photogrammetry" in kinds and photo is not None and full.photogrammetry is not None
            and _block_diagonal(photo.covariance)):
        jobs += [("photogrammetry", i) for i, r in enumerate(full.photogrammetry.residuals)]
    if inp.markers is not None:
        for i, o in enumerate(inp.markers.observations):
            if not o.use or o.scan not in full.transforms:
                continue
            k = "stickers" if o.kind == STICKER_CLASS else "cones"
            if k in kinds and (o.scan, o.marker) in testable:  # nothing else checks the others
                jobs.append((k, i))
    if "edges" in kinds:
        tested_edges = {(e.source, e.target) for e in full.edges if e.test is not None}
        jobs += [("edges", i) for i, e in enumerate(inp.edges) if (e.source, e.target) in tested_edges]
    out = {"version": LEAVE_ONE_OUT_VERSION, "adjustment_id": doc.get("adjustment_id"),
           "adjustment_created": doc.get("created"), "photogrammetry": {}, "observations": {}, "edges": {}}
    for step, (kind, i) in enumerate(jobs):
        if cancelled is not None and cancelled():
            return None
        if kind == "edges":
            e = inp.edges[i]
            if progress is not None:
                progress(f"edge {e.source}–{e.target} left out", step / len(jobs))
            try:
                b = dc_replace(inp, edges=inp.edges[:i] + inp.edges[i + 1:]).adjust(used, **start)
            except ValueError:
                continue  # without it a scan is undetermined: not tested
            ws = b.classes["edges"].weight_scale if "edges" in b.classes else 1.0
            t = edge_prediction_test(b, e, ws)
            if t is not None:
                out["edges"][f"{e.source}/{e.target}"] = {**_test(t), "exact": True}
            continue
        if kind == "photogrammetry":
            r = full.photogrammetry.residuals[i]
            j = photo.names.index(r.name)
            keep = [q for q in range(len(photo.names)) if q != j]
            rows = [3 * q + c for q in keep for c in range(3)]
            sub = dc_replace(photo, names=tuple(photo.names[q] for q in keep),
                             markers=tuple(photo.markers[q] for q in keep), xyz=photo.xyz[keep],
                             covariance=photo.covariance[np.ix_(rows, rows)])
            if progress is not None:
                progress(f"photogrammetry {r.name} left out", step / len(jobs))
            try:
                b = dc_replace(inp, photogrammetry=sub).adjust(used, **start)
            except ValueError:
                continue  # without it something is undetermined: not tested
            if r.marker not in b.markers or b.photogrammetry is None:
                continue
            S, ph = b.photogrammetry.similarity, b.photogrammetry
            p = photo.xyz[j]
            Y = S.scale * S.rotation @ (p - ph.centroid)
            cols = {b.marker_columns[r.marker]: -np.eye(3)}
            w = _similarity_columns(b)
            if w:
                c0 = b.covariance.shape[0] - w
                blk = np.hstack([-skew(Y), np.eye(3)] + ([Y[:, None]] if w == 7 else []))
                cols[c0] = blk
            scale = b.classes["photogrammetry"].weight_scale if "photogrammetry" in b.classes else 1.0
            t = _prediction_test(b, S.apply(p) - b.markers[r.marker], cols,
                                 _photo_block(photo, j, S) / scale)
            out["photogrammetry"][r.name] = {**_test(t), "exact": True}
        else:
            o = inp.markers.observations[i]
            if progress is not None:
                progress(f"{o.scan}/{o.marker} left out", step / len(jobs))
            rest = dc_replace(inp.markers, observations=inp.markers.observations[:i] + inp.markers.observations[i + 1:])
            try:
                b = dc_replace(inp, markers=rest).adjust(used, **start)
            except ValueError:
                continue
            if o.scan not in b.transforms:
                continue
            T = b.transforms[o.scan]
            x = np.asarray(o.xyz, dtype=np.float64)
            y = T[:3, :3] @ x + T[:3, 3]
            cols = {}
            if o.scan in b.scan_columns:
                cols[b.scan_columns[o.scan]] = np.hstack([-skew(y - b.origin), np.eye(3)])
            C_pred = np.zeros((3, 3))
            if o.marker in b.markers:
                pred = b.markers[o.marker]
                cols[b.marker_columns[o.marker]] = -np.eye(3)
            elif photo is not None and o.marker in photo.markers and b.photogrammetry is not None:
                # no other scan sees the sticker: its photogrammetry point, moved by the similarity, predicts it
                j = photo.markers.index(o.marker)
                S, ph = b.photogrammetry.similarity, b.photogrammetry
                p = photo.xyz[j]
                pred = S.apply(p)
                ws = b.classes["photogrammetry"].weight_scale if "photogrammetry" in b.classes else 1.0
                C_pred = _photo_block(photo, j, S) / ws
                w = _similarity_columns(b)
                if w:
                    Y = S.scale * S.rotation @ (p - ph.centroid)
                    cols[b.covariance.shape[0] - w] = -np.hstack([-skew(Y), np.eye(3)] + ([Y[:, None]] if w == 7 else []))
            else:
                continue  # nothing else observes it: not tested
            from cloudet.registration.adjust import marker_class_key

            key = marker_class_key(o.kind)
            if o.normal is not None and o.sigma_n_mm is not None:
                nr = T[:3, :3] @ np.asarray(o.normal, dtype=np.float64)
                P = np.outer(nr, nr)
                sn = b.classes.get(f"{key}:normal")
                st = b.classes.get(f"{key}:tangent")
                C = (o.sigma_n_mm ** 2 / (sn.weight_scale if sn else 1.0)) * P + (
                    o.sigma_t_mm ** 2 / (st.weight_scale if st else 1.0)) * (np.eye(3) - P)
            else:
                sig = inp.markers.sigma_of(o)
                c = b.classes.get(key)
                C = (sig ** 2 / (c.weight_scale if c else 1.0)) * np.eye(3)
            t = _prediction_test(b, y - pred, cols, C + C_pred)
            out["observations"][f"{o.scan}/{o.marker}"] = {**_test(t), "exact": True}
    if progress is not None:
        progress("done", 1.0)
    if save:
        if (load_registration(root) or {}).get("adjustment_id") != out["adjustment_id"]:
            raise ValueError("the registration changed during the check: its result is not saved")
        write_json_atomic(leave_one_out_path(root), out)
    return out


def load_leave_one_out(root: str | Path, doc: dict | None, *, old: bool = False) -> dict | None:
    """The saved exact check of the adjustment ``doc`` (None when there is none, or it is another's).
    With ``old``, also another adjustment's check, marked ``"stale": True`` (shown as old, never as
    the adjustment's own: v2.3 E)."""
    path = leave_one_out_path(root)
    if doc is None or not path.is_file():
        return None
    try:
        res = read_json(path)
    except (OSError, ValueError):
        return None
    if not isinstance(res, dict) or res.get("version") != LEAVE_ONE_OUT_VERSION:
        return None
    if res.get("adjustment_id") == doc.get("adjustment_id"):
        return res
    return {**res, "stale": True} if old else None
