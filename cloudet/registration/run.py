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
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from cloudet.core.plyio import read_ply_xyz
from cloudet.project.store import RegistrationParams
from cloudet.registration._jsonio import read_json, write_json_atomic
from cloudet.registration.adjust import Adjustment, adjust
from cloudet.registration.icp import IcpResult, pair_icp
from cloudet.registration.markers import MarkerSet, load_markers
from cloudet.project.cloud_identity import cloud_identity, legacy_record_matches
from cloudet.registration.scans import Scan, ScanSet, load_scans, resolve_cloud_path
from cloudet.registration.stickers import STICKER_CLASS

__all__ = [
    "EdgeRecord",
    "accepted_edges",
    "EdgeSet",
    "RegistrationResult",
    "adjust_project",
    "compute_edges",
    "EdgeFreshness",
    "edge_freshness",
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


def _fingerprint(root: Path, scan: Scan) -> dict:
    """The scan's cloud by content (cloudet.project.cloud_identity): the same wherever the project lives."""
    return cloud_identity(resolve_cloud_path(root, scan))


def _same_cloud(recorded, fp: dict, root: Path, scan: Scan) -> bool:
    """``recorded`` (an index's or a thinned cloud's fingerprint) is the cloud ``fp`` describes. One
    written before the identity was by content (absolute path + mtime) matches while that file has
    not moved or changed."""
    if not isinstance(recorded, dict):
        return False
    if "sample_sha1" in recorded or "cloud" not in recorded:
        return recorded == fp
    return legacy_record_matches(recorded, resolve_cloud_path(root, scan), path_key="cloud", size_key="size")


def _thinned_cloud(root: Path, scan: Scan, voxel_mm: float, fp: dict) -> np.ndarray:
    """Thinned cloud of ``scan``, cached in ``scans/<id>/cache``."""
    cache = root / "scans" / scan.id / "cache"
    stem = f"register_v{voxel_mm:g}"
    npy, meta = cache / f"{stem}.npy", cache / f"{stem}.json"
    if npy.is_file() and meta.is_file():
        try:
            if _same_cloud(read_json(meta), fp, root, scan):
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


@dataclass
class EdgeFreshness:
    """How the saved ICP edges stand against the clouds and the ICP settings now (read only)."""

    computed: bool  # an edge index exists
    stale_scans: list[str] = field(default_factory=list)  # enabled scans whose cloud is not the one used
    params_changed: bool = False  # the ICP settings differ from the ones the edges were computed with

    @property
    def stale(self) -> bool:
        return not self.computed or bool(self.stale_scans) or self.params_changed


def edge_freshness(root: str | Path, params: RegistrationParams | None = None) -> EdgeFreshness:
    """Whether :func:`compute_edges` would compute anything (nothing is computed or written)."""
    root = Path(root)
    params = params or RegistrationParams()
    scans = load_scans(root)
    old = _read_index(root)
    if scans is None or old is None:
        return EdgeFreshness(computed=False)
    recorded = old.get("scans", {})
    stale = []
    for s in scans.enabled():
        try:
            if not _same_cloud(recorded.get(s.id), _fingerprint(root, s), root, s):
                stale.append(s.id)
        except OSError:  # the cloud is missing
            stale.append(s.id)
    return EdgeFreshness(computed=True, stale_scans=stale, params_changed=old.get("params") != _edge_key(params))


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
    fps = {s.id: _fingerprint(root, s) for s in enabled}
    key = _edge_key(params)

    old = None if force else _read_index(root)
    old_pairs: dict[tuple[str, str], dict] = {}
    old_centers: dict[str, list] = {}
    if old is not None and old.get("params") == key:
        old_fps = old.get("scans", {})
        by_id = {s.id: s for s in enabled}
        fresh = {sid for sid, fp in fps.items() if _same_cloud(old_fps.get(sid), fp, root, by_id[sid])}
        old_pairs = {
            (p["source"], p["target"]): p
            for p in old.get("pairs", [])
            if p["source"] in fresh and p["target"] in fresh
        }
        old_centers = {k: v for k, v in old.get("centers", {}).items() if k in fresh}
    cached = load_edges(root, scans) if old_pairs else None

    pairs = list(itertools.combinations([s.id for s in enabled], 2))
    todo = [p for p in pairs if p not in old_pairs]
    by_id = {s.id: s for s in enabled}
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
    """Adjustment plus which edges were used (``edge_status[(a, b)] = (used, reason)``)."""

    adjustment: Adjustment
    params: RegistrationParams
    edge_status: dict[tuple[str, str], tuple[bool, str]]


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


def adjust_project(
    root: str | Path,
    params: RegistrationParams | None = None,
    edges: EdgeSet | None = None,
    *,
    save: bool = True,
) -> RegistrationResult:
    """Joint adjustment of the enabled scans from markers and accepted edges.

    ``edges`` defaults to the cached ones (none: markers only). With
    ``save`` writes ``transforms.json`` and ``covariance.npz``.
    """
    root = Path(root)
    params = params or RegistrationParams()
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    markers = load_markers(root)
    edges = edges if edges is not None else (load_edges(root, scans) or EdgeSet())

    use, status = accepted_edges(edges, params)

    from cloudet.registration.photogrammetry import photogrammetry_observations

    result = adjust(
        scans,
        with_sticker_sigmas(markers, params),
        use,
        centers=edges.centers or None,
        variance_components=params.variance_components,
        fixed_variance=held_classes(params),
        photogrammetry=photogrammetry_observations(root, params, markers),
    )
    out = RegistrationResult(result, params, status)
    if save:
        save_registration(root, out)
    return out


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


def _observation(o) -> dict:
    d = {
        "scan": o.scan,
        "marker": o.marker,
        "kind": o.kind,
        "residual_mm": _vec(o.residual_mm, 5),
        "sigma_mm": float(o.sigma_mm),
        "normalized": round(o.normalized, 3),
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
             "normalized": round(r.normalized, 3)}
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
                **({"chi2": round(float(used[p].chi2), 4), "dof": int(used[p].dof)} if p in used else {}),
            }
            for p, (ok, why) in res.edge_status.items()
        ],
        "observations": [_observation(o) for o in a.observations],
    }
    if a.photogrammetry is not None:
        doc["photogrammetry"] = (_photogrammetry(a.photogrammetry) if a.photogrammetry.covariance.size
                                 else {"unused": list(a.photogrammetry.unused), "points": []})
    path = write_json_atomic(transforms_path(root, name), doc)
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
    )
    os.replace(tmp, cov)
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
