"""Project directory I/O (the pipeline's on-disk contract).

Naming convention for this package
----------------------------------
* ``load_*`` / ``save_*`` — project-domain objects (settings, groups, caches,
  manifest).
* ``read_*`` / ``write_*`` — raw file formats only (e.g. PLY via ``plyio``).

Layout::

    <project>/
      manifest.json        units, source cloud info, detection params,
                           software version (written on every save)
      settings.json        sectioned picker settings (versioned schema)
      scans.json           multi-scan projects: the point clouds (input;
                           see cloudet.registration)
      registration/        markers.json (marker observations, input);
                           later transforms.json (output)
      cache/               optional VoxelHashGrid / display-downsample
                           acceleration (not required to reload groups;
                           rebuilt if missing or stale)
      groups/
        group_000.ply          points, double precision
        group_000.json         metadata + fit summary (no pickle anywhere)
        group_000_indices.npy  indices into the source cloud (plain npy)
        group_000_p0_indices.npy  optional: inliers used to fit plane p0
        group_000_p1_indices.npy  optional: inliers used to fit plane p1
        group_000_cyl0_indices.npy  optional: inliers used to fit cylinder 0
        group_000_cir0_indices.npy  optional: inliers used to fit circle 0

Reproducibility rule: everything needed to interpret the groups is baked
into manifest.json / group json at save time; nothing depends on the
mutable settings file.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import cloudet
from cloudet.fit.picking import PickParams
from cloudet.core.circle import Circle
from cloudet.core.circular_feature import CircularFeatureParams
from cloudet.core.cylinder import Cylinder
from cloudet.core.plane import Plane
from cloudet.core.plyio import write_ply_xyz
from cloudet.project.schema import (
    circle_from_json,
    circle_to_json,
    cylinder_from_json,
    cylinder_to_json,
    migrate_group_doc,
    plane_from_json,
    plane_to_json,
)
from cloudet.project.osfiles import glob_files

__all__ = [
    "SourceInfo",
    "CloudetSettings",
    "MarkerSettings",
    "RegistrationParams",
    "FittedPlane",
    "FittedCylinder",
    "FittedCircle",
    "save_group",
    "save_manifest",
    "load_manifest",
    "load_group_indices",
    "prune_groups",
    "load_plane_inlier_indices",
    "load_cylinder_inlier_indices",
    "load_circle_inlier_indices",
    "plane_inlier_indices_path",
    "cylinder_inlier_indices_path",
    "circle_inlier_indices_path",
    "load_group_doc",
    "load_group_docs",
    "load_group_fit",
    "load_fitted_plane",
    "load_fitted_cylinder",
    "load_fitted_circle",
    "load_settings",
    "save_settings",
]


@dataclass(frozen=True)
class SourceInfo:
    path: str
    n_points: int
    size_bytes: int | None = None


@dataclass
class ViewSettings:
    """GUI preferences (units mm where applicable).

    Display downsampling only affects rendering; picking, fitting and
    saving always use the full-resolution cloud. Large clouds crash the
    renderer if sent unfiltered, so ``display_max_points`` is a hard
    cap enforced by random subsampling after the optional voxel filter.
    """

    base_point_size: float = 1.0
    active_point_size: float = 6.0
    inactive_point_size: float = 2.5
    display_voxel_size_mm: float = 0.5  # 0 = no voxel filter
    display_max_points: int = 4_000_000  # hard cap per geometry
    # Other scans shown with the open one are context only: cap them lower,
    # so a checked overlay does not double the first render after a switch.
    overlay_max_points: int = 1_000_000
    # Display-only decimation: "auto" is CuPy when available, else numpy.
    display_downsample_backend: str = "auto"  # auto | numpy | open3d | cupy
    axis_size_mm: float = 100.0
    axis_margin_mm: float = 20.0
    # Multi-scan RAM cloud cache (besides the open scan): max points kept.
    cloud_cache_max_points: int = 20_000_000


@dataclass(frozen=True)
class RegistrationParams:
    """Settings of :mod:`cloudet.registration.run` (mm).

    ICP edges (cached; changing these recomputes them): ``voxel_mm`` thinning
    of each scan, ``overlap_mm`` ICP correspondence radius (also the overlap
    test), ``min_overlap_points`` estimated overlap below which a pair is not
    tried, ``block_mm`` block size of the correlated-residual information,
    ``max_iterations``. Applied at adjustment time: ``long_sigma_mm`` (δ,
    error shared by a whole overlap; 0 = none), edge acceptance
    (``min_blocks``, ``min_inliers``), variance component estimation, the
    a-priori sticker noise along the face normal ``sticker_sigma_normal_mm``
    and in the face ``sticker_sigma_tangent_mm`` (the one source of it:
    markers.json does not keep it for stickers; the starting point of
    variance component estimation), and whether estimation leaves either part as
    given (``hold_sticker_normal``, ``hold_sticker_tangent``; with both, also
    stickers without a normal), and the photogrammetry settings below. The
    sticker defaults were estimated from 27 stickers
    seen by several scans with cones and edges (2026-11).
    """

    voxel_mm: float = 2.0
    overlap_mm: float = 3.0
    min_overlap_points: int = 3000
    block_mm: float = 100.0
    max_iterations: int = 60
    long_sigma_mm: float = 0.05
    min_blocks: int = 10
    min_inliers: int = 3000
    variance_components: bool = True
    sticker_sigma_normal_mm: float = 0.10
    sticker_sigma_tangent_mm: float = 0.21
    hold_sticker_normal: bool = False
    hold_sticker_tangent: bool = False
    # Photogrammetry (registration/photogrammetry.json, matched in
    # photogrammetry_matches.json): used when both files are there.
    use_photogrammetry: bool = True
    photogrammetry_sigma_mm: float = 0.2  # per coordinate, for points without a sigma of their own
    photogrammetry_fixed_scale: bool = False  # hold its scale at 1 (same units as the scans)
    hold_photogrammetry: bool = False  # variance components leave its noise as given
    photogrammetry_match_mm: float = 2.0  # a point and a sticker farther apart are not paired
    photogrammetry_units: str = "mm"  # of the coordinates in an imported CSV


@dataclass(frozen=True)
class MarkerSettings:
    """Storing marker circles (Fit marker, Detect): a new circle whose centre
    is within ``duplicate_mm`` of a marker circle of the same scan is the
    same sticker (asked: replace it, or add nothing). Detect's circles get
    their centre from the rim fit started there; one that moves more than
    ``rim_max_move_mm`` has landed on another edge and is not stored."""

    duplicate_mm: float = 1.0
    rim_max_move_mm: float = 1.0


@dataclass
class CloudetSettings:
    detection: PickParams = PickParams()
    view: ViewSettings = None  # type: ignore[assignment]
    features: CircularFeatureParams = CircularFeatureParams()
    registration: RegistrationParams = RegistrationParams()
    markers: MarkerSettings = MarkerSettings()

    def __post_init__(self):
        if self.view is None:
            self.view = ViewSettings()


def save_settings(project_dir: str | Path, settings: CloudetSettings) -> Path:
    path = Path(project_dir) / "settings.json"
    doc = {
        "version": 1,
        "units": "mm",
        "detection": asdict(settings.detection),
        "view": asdict(settings.view),
        "features": asdict(settings.features),
        "registration": asdict(settings.registration),
        "markers": asdict(settings.markers),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return path


def load_settings(project_dir: str | Path, warn=print) -> CloudetSettings:
    path = Path(project_dir) / "settings.json"
    if not path.exists():
        return CloudetSettings()
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("version", 1) != 1:
        warn(f"settings version {doc.get('version')} is newer than supported (1)")

    from dataclasses import replace

    def build(cls, section: str, data: dict | None = None):
        raw = dict(data if data is not None else doc.get(section, {}))
        known = {f: raw[f] for f in cls.__dataclass_fields__ if f in raw}
        unknown = set(raw) - set(known)
        if unknown:
            warn(f"settings: ignoring unknown keys in [{section}]: {sorted(unknown)}")
        return cls(**known)

    det_raw = dict(doc.get("detection", {}))
    view_raw = dict(doc.get("view", {}))
    # Legacy: compute_backend lived under view; prefer detection if both exist.
    legacy_compute = view_raw.pop("compute_backend", None)
    if "compute_backend" not in det_raw and legacy_compute is not None:
        det_raw["compute_backend"] = legacy_compute

    detection = build(PickParams, "detection", det_raw)
    if detection.ransac_backend == "numpy":
        detection = replace(detection, ransac_backend="seeded")

    reg_raw = dict(doc.get("registration", {}))
    # Legacy: one switch held both parts of the sticker noise (ignored once
    # either new key is there: a file written since has both).
    old_hold = reg_raw.pop("hold_sticker_sigma", None)
    if old_hold is not None and not {"hold_sticker_normal", "hold_sticker_tangent"} & reg_raw.keys():
        reg_raw["hold_sticker_normal"] = reg_raw["hold_sticker_tangent"] = bool(old_hold)

    return CloudetSettings(
        detection=detection,
        view=build(ViewSettings, "view", view_raw),
        features=build(CircularFeatureParams, "features"),
        registration=build(RegistrationParams, "registration", reg_raw),
        markers=build(MarkerSettings, "markers"),
    )


def save_manifest(
    project_dir: str | Path,
    source: SourceInfo,
    detection: PickParams,
    n_groups: int,
) -> Path:
    path = Path(project_dir) / "manifest.json"
    doc = {
        "version": 1,
        "units": "mm",
        "source": asdict(source),
        "detection": asdict(detection),
        "n_groups": n_groups,
        "software": {"cloudet": cloudet.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return path


def load_manifest(project_dir: str | Path) -> dict | None:
    path = Path(project_dir) / "manifest.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _jsonable_fit_summary(fit_summary: dict | None) -> dict | None:
    """Drop GUI-only numpy caches; keep plane/cylinder/circle equations."""
    if not fit_summary:
        return fit_summary
    out: dict = {}

    planes = fit_summary.get("planes")
    if isinstance(planes, list):
        keep = (
            "plane_index",
            "normal",
            "d",
            "abcd",  # accepted on input; rewritten below
            "n_points",
            "status",
            "reasons",
            "bimodal",
            "mad_sigma_mm",
            "threshold_mm",
            "source_plane_index",
            "n_selected",
            "name",
            "inlier_indices_file",
            "inlier_n",
            "feature_side",  # no longer read (detection tries both sides); kept as saved
        )
        out_planes = []
        for p in planes:
            if not isinstance(p, dict):
                continue
            entry = {k: p[k] for k in keep if k in p}
            try:
                plane = plane_from_json(entry)
            except (KeyError, TypeError, ValueError):
                continue
            entry.update(plane_to_json(plane))
            entry.pop("abcd", None)
            out_planes.append(entry)
        out["planes"] = out_planes

    cyl_keep = (
        "cylinder_index",
        "point",
        "direction",
        "diameter_mm",
        "diameter_fixed",
        "n_points",
        "status",
        "reasons",
        "mad_sigma_mm",
        "threshold_mm",
        "name",
        "inlier_indices_file",
        "inlier_n",
    )
    cylinders = fit_summary.get("cylinders")
    if isinstance(cylinders, list):
        out_cyl = []
        for c in cylinders:
            if not isinstance(c, dict):
                continue
            entry = {k: c[k] for k in cyl_keep if k in c}
            try:
                cyl = cylinder_from_json(entry)
            except (KeyError, TypeError, ValueError):
                continue
            entry.update(cylinder_to_json(cyl))
            out_cyl.append(entry)
        out["cylinders"] = out_cyl

    cir_keep = (
        "circle_index",
        "center",
        "normal",
        "diameter_mm",
        "diameter_fixed",
        "n_points",
        "status",
        "reasons",
        "mad_sigma_mm",
        "threshold_mm",
        "name",
        "name_auto",
        "support_plane_index",
        "n_selected",
        "inlier_indices_file",
        "inlier_n",
        "center_sigma_mm",
        "normal_offset_mm",
        "feature_normal",
        "feature_quality",
        "feature_params",
        "dot",  # marker point record: local face + silver-dot height (core.circle.marker_dot)
        "rim_check",  # rim fits: scan lines and an independent centre (stickers.rim_check)
        "rim_refit",  # Detect's circles: the rim fit started at its centre (moved, or why it failed)
        "rim_finish",  # rim fits made before the finish: how far it moved them (or why it failed)
    )
    circles = fit_summary.get("circles")
    if isinstance(circles, list):
        out_cir = []
        for c in circles:
            if not isinstance(c, dict):
                continue
            entry = {k: c[k] for k in cir_keep if k in c}
            try:
                cir = circle_from_json(entry)
            except (KeyError, TypeError, ValueError):
                continue
            entry.update(circle_to_json(cir))
            out_cir.append(entry)
        out["circles"] = out_cir

    # Pass through legacy / non-primitive fit payloads unchanged.
    if not out:
        return fit_summary
    return out


def save_group(
    project_dir: str | Path,
    group_id: int,
    name: str,
    points: np.ndarray,
    indices: np.ndarray | None,
    coarse_plane: np.ndarray | None,
    clicked: np.ndarray | None,
    color: np.ndarray | None = None,
    detection: PickParams | None = None,
    fit_summary: dict | None = None,
) -> Path:
    """Write one group (ply + json + optional indices.npy). Returns json path.

    When ``fit_summary`` planes / cylinders / circles carry ``inlier_local``
    (indices into ``indices``) or ``inlier_source`` (indices into the source
    cloud), each entity is also written as
    ``group_{id:03d}_{p|cyl|cir}{k}_indices.npy``.
    """
    groups_dir = Path(project_dir) / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)

    ply_name = f"group_{group_id:03d}.ply"
    write_ply_xyz(groups_dir / ply_name, points)

    indices_name = None
    if indices is not None:
        indices_name = f"group_{group_id:03d}_indices.npy"
        np.save(groups_dir / indices_name, np.asarray(indices, dtype=np.int64))

    doc = {
        "version": 1,
        "units": "mm",
        "group_id": int(group_id),
        "name": str(name),
        "num_points": int(len(points)),
        "ply_file": ply_name,
        "indices_file": indices_name,
        "coarse_plane": None if coarse_plane is None else np.asarray(coarse_plane).tolist(),
        "clicked": None if clicked is None else np.asarray(clicked).tolist(),
        "color": None if color is None else np.asarray(color).tolist(),
        "detection": None if detection is None else asdict(detection),
        "fit": _write_fit_inlier_files(project_dir, group_id, indices, fit_summary),
        "software": {"cloudet": cloudet.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    json_path = groups_dir / f"group_{group_id:03d}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return json_path


def prune_groups(project_dir: str | Path, keep_ids) -> list[Path]:
    """Delete the files of saved groups whose id is not in ``keep_ids``.

    For a session that holds every saved group (loaded or switched in), so
    groups deleted in the session do not come back on the next load.
    """
    groups_dir = Path(project_dir) / "groups"
    if not groups_dir.is_dir():
        return []
    keep = {int(k) for k in keep_ids}
    removed = []
    for js in glob_files(groups_dir, "group_*.json"):
        try:
            gid = int(js.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if gid in keep:
            continue
        stem = f"group_{gid:03d}"
        for p in list(glob_files(groups_dir, f"{stem}.*")) + list(glob_files(groups_dir, f"{stem}_*")):
            p.unlink()
            removed.append(p)
    return removed


def load_group_indices(project_dir: str | Path, group_id: int) -> np.ndarray | None:
    path = Path(project_dir) / "groups" / f"group_{group_id:03d}_indices.npy"
    if not path.exists():
        return None
    return np.load(path)  # plain int64 npy, no pickle


def plane_inlier_indices_path(
    project_dir: str | Path, group_id: int, plane_index: int
) -> Path:
    return (
        Path(project_dir)
        / "groups"
        / f"group_{int(group_id):03d}_p{int(plane_index)}_indices.npy"
    )


def cylinder_inlier_indices_path(
    project_dir: str | Path, group_id: int, cylinder_index: int
) -> Path:
    return (
        Path(project_dir)
        / "groups"
        / f"group_{int(group_id):03d}_cyl{int(cylinder_index)}_indices.npy"
    )


def circle_inlier_indices_path(
    project_dir: str | Path, group_id: int, circle_index: int
) -> Path:
    return (
        Path(project_dir)
        / "groups"
        / f"group_{int(group_id):03d}_cir{int(circle_index)}_indices.npy"
    )


def load_plane_inlier_indices(
    project_dir: str | Path, group_id: int, plane_index: int
) -> np.ndarray | None:
    """Indices into the source cloud used to fit one plane (int64 npy)."""
    path = plane_inlier_indices_path(project_dir, group_id, plane_index)
    if not path.exists():
        return None
    return np.load(path)


def load_cylinder_inlier_indices(
    project_dir: str | Path, group_id: int, cylinder_index: int
) -> np.ndarray | None:
    """Indices into the source cloud used to fit one cylinder (int64 npy)."""
    path = cylinder_inlier_indices_path(project_dir, group_id, cylinder_index)
    if not path.exists():
        return None
    return np.load(path)


def load_circle_inlier_indices(
    project_dir: str | Path, group_id: int, circle_index: int
) -> np.ndarray | None:
    """Indices into the source cloud used to fit one circle (int64 npy)."""
    path = circle_inlier_indices_path(project_dir, group_id, circle_index)
    if not path.exists():
        return None
    return np.load(path)


def _source_inliers_from_entry(
    src: dict,
    group_indices: np.ndarray | None,
    *,
    label: str,
) -> np.ndarray | None:
    """Resolve source-cloud inlier indices from ``inlier_source`` / ``inlier_local``."""
    source = src.get("inlier_source")
    local = src.get("inlier_local")
    if source is not None:
        return np.asarray(source, dtype=np.int64)
    if local is not None and group_indices is not None:
        gidx = np.asarray(group_indices, dtype=np.int64)
        loc = np.asarray(local, dtype=np.int64)
        if loc.size and (loc.min() < 0 or loc.max() >= len(gidx)):
            raise ValueError(f"{label}: inlier_local out of range for group indices")
        return gidx[loc]
    return None


def _write_kind_inlier_files(
    *,
    project_dir: Path,
    group_id: int,
    group_indices: np.ndarray | None,
    summary_entries: list,
    src_entries: list,
    index_key: str,
    path_fn,
    label_kind: str,
    written: set[str],
) -> None:
    for i, entry in enumerate(summary_entries):
        if not isinstance(entry, dict):
            continue
        idx_i = int(entry.get(index_key, i))
        src = (
            src_entries[i]
            if i < len(src_entries) and isinstance(src_entries[i], dict)
            else {}
        )
        path = path_fn(project_dir, group_id, idx_i)
        label = f"group {group_id} {label_kind}{idx_i}"
        idx = _source_inliers_from_entry(src, group_indices, label=label)
        if idx is None:
            if path.exists():
                path.unlink()
            entry.pop("inlier_indices_file", None)
            entry.pop("inlier_n", None)
            continue
        np.save(path, idx)
        written.add(path.name)
        entry["inlier_indices_file"] = path.name
        entry["inlier_n"] = int(len(idx))
        if "n_points" not in entry:
            entry["n_points"] = int(len(idx))


def _cleanup_kind_inlier_files(
    groups_dir: Path, group_id: int, kind_token: str, written: set[str]
) -> None:
    """Remove stale ``group_XXX_{kind}<k>_indices.npy`` not rewritten this save (cloudet's names only)."""
    import re

    own = re.compile(rf"group_{int(group_id):03d}_{kind_token}\d+_indices\.npy")
    for leftover in glob_files(groups_dir, f"group_{int(group_id):03d}_{kind_token}*_indices.npy"):
        if own.fullmatch(leftover.name) and leftover.name not in written:
            leftover.unlink()


def _write_fit_inlier_files(
    project_dir: str | Path,
    group_id: int,
    group_indices: np.ndarray | None,
    fit_summary: dict | None,
) -> dict | None:
    """Persist per-entity inliers next to the group; return JSON-safe fit."""
    summary = _jsonable_fit_summary(fit_summary)
    if not summary:
        return summary
    groups_dir = Path(project_dir) / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    gidx = None if group_indices is None else np.asarray(group_indices, dtype=np.int64)
    raw = fit_summary or {}
    written: set[str] = set()

    if isinstance(summary.get("planes"), list):
        _write_kind_inlier_files(
            project_dir=Path(project_dir),
            group_id=group_id,
            group_indices=gidx,
            summary_entries=summary["planes"],
            src_entries=list(raw.get("planes") or []),
            index_key="plane_index",
            path_fn=plane_inlier_indices_path,
            label_kind="p",
            written=written,
        )
    _cleanup_kind_inlier_files(groups_dir, group_id, "p", written)

    if isinstance(summary.get("cylinders"), list):
        _write_kind_inlier_files(
            project_dir=Path(project_dir),
            group_id=group_id,
            group_indices=gidx,
            summary_entries=summary["cylinders"],
            src_entries=list(raw.get("cylinders") or []),
            index_key="cylinder_index",
            path_fn=cylinder_inlier_indices_path,
            label_kind="cyl",
            written=written,
        )
    _cleanup_kind_inlier_files(groups_dir, group_id, "cyl", written)

    if isinstance(summary.get("circles"), list):
        _write_kind_inlier_files(
            project_dir=Path(project_dir),
            group_id=group_id,
            group_indices=gidx,
            summary_entries=summary["circles"],
            src_entries=list(raw.get("circles") or []),
            index_key="circle_index",
            path_fn=circle_inlier_indices_path,
            label_kind="cir",
            written=written,
        )
    _cleanup_kind_inlier_files(groups_dir, group_id, "cir", written)

    return summary


# Backward-compatible alias (tests / older call sites).
_write_plane_inlier_files = _write_fit_inlier_files


@dataclass(frozen=True)
class FittedPlane:
    """One fitted plane loaded from a saved group JSON."""

    group_id: int
    group_name: str
    plane_index: int
    plane: Plane
    quality: dict


@dataclass(frozen=True)
class FittedCylinder:
    """One fitted cylinder loaded from a saved group JSON."""

    group_id: int
    group_name: str
    cylinder_index: int
    cylinder: Cylinder
    quality: dict


@dataclass(frozen=True)
class FittedCircle:
    """One fitted circle loaded from a saved group JSON."""

    group_id: int
    group_name: str
    circle_index: int
    circle: Circle
    quality: dict


def load_group_doc(project_dir: str | Path, group_id: int) -> dict | None:
    """Load one ``groups/group_{id:03d}.json`` document, or None if missing."""
    path = Path(project_dir) / "groups" / f"group_{int(group_id):03d}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return migrate_group_doc(json.load(f))


def load_group_docs(project_dir: str | Path) -> list[dict]:
    """Readable ``groups/group_*.json`` documents (sorted by group_id).

    Readability is decided once, in :func:`cloudet.project.group_files.scan_group_docs`;
    unreadable groups are skipped with a warning, so one broken file does not
    stop registration, markers or the CLI.
    """
    from cloudet.project.group_files import recover, scan_group_docs, warn_unreadable

    recover(Path(project_dir))
    groups_dir = Path(project_dir) / "groups"
    if not groups_dir.is_dir():
        raise FileNotFoundError(f"no groups/ directory in {project_dir}")
    docs, bad = scan_group_docs(Path(project_dir))
    warn_unreadable(Path(project_dir), bad)
    return docs


def load_group_fit(
    project_dir: str | Path,
    group_id: int,
    group_indices: np.ndarray | None = None,
) -> dict | None:
    """Restore ``fit`` (planes, cylinders, circles) from a saved group JSON.

    Attaches inlier arrays when ``group_*_{p|cyl|cir}*_indices.npy`` exist.
    Returns None when the group has no fit entities. An entity that cannot be
    read raises (the caller marks the whole group unreadable).
    """
    doc = load_group_doc(project_dir, group_id)
    if not doc:
        return None
    fit = doc.get("fit")
    if not isinstance(fit, dict):
        return None

    gidx = None if group_indices is None else np.asarray(group_indices, dtype=np.int64)
    sorter = None  # stable argsort of gidx, made on first use

    def _local_of(src: np.ndarray) -> np.ndarray | None:
        """Positions of ``src`` in the group (the last one for repeated values); None if any is missing."""
        nonlocal sorter
        if sorter is None:
            # group indices are usually ascending already (picks, merges)
            ascending = len(gidx) < 2 or bool(np.all(gidx[1:] > gidx[:-1]))
            sorter = slice(None) if ascending else np.argsort(gidx, kind="stable")
        ordered = gidx[sorter]
        pos = np.searchsorted(ordered, src, side="right") - 1
        if len(src) and (pos.min() < 0 or not np.array_equal(ordered[np.maximum(pos, 0)], src)):
            return None
        if isinstance(sorter, slice):
            return pos.astype(np.int64, copy=False)
        return sorter[pos].astype(np.int64, copy=False)

    def _attach_inliers(entry: dict, src: np.ndarray | None) -> None:
        if src is None:
            return
        src = np.asarray(src, dtype=np.int64)
        entry["inlier_source"] = src
        entry["inlier_n"] = int(len(src))
        if gidx is not None:
            local = _local_of(src)
            if local is not None:
                entry["inlier_local"] = local

    planes: list[dict] = []
    raw_planes = fit.get("planes")
    if isinstance(raw_planes, list):
        for p in raw_planes:
            plane_from_json(p)  # raises: a group is never loaded with planes dropped
            entry = dict(p)
            pi = int(entry.get("plane_index", 0))
            _attach_inliers(entry, load_plane_inlier_indices(project_dir, group_id, pi))
            planes.append(entry)

    cylinders: list[dict] = []
    for c in fit.get("cylinders") or []:
        cyl = cylinder_from_json(c)  # raises instead of dropping the cylinder
        entry = dict(c)
        entry.update(cylinder_to_json(cyl))
        ci = int(entry.get("cylinder_index", 0))
        _attach_inliers(
            entry, load_cylinder_inlier_indices(project_dir, group_id, ci)
        )
        cylinders.append(entry)

    circles: list[dict] = []
    for c in fit.get("circles") or []:
        cir = circle_from_json(c)  # raises instead of dropping the circle
        entry = dict(c)
        entry.update(circle_to_json(cir))
        ci = int(entry.get("circle_index", 0))
        _attach_inliers(entry, load_circle_inlier_indices(project_dir, group_id, ci))
        circles.append(entry)

    if not planes and not cylinders and not circles:
        return None
    out: dict = {"planes": planes}
    if cylinders:
        out["cylinders"] = cylinders
    if circles:
        out["circles"] = circles
    return out


def _planes_from_fit(fit: dict | None, *, group_label: str) -> list[dict]:
    if fit is None:
        raise ValueError(f"{group_label}: no fit summary saved; run Fit then save")
    planes = fit.get("planes")
    if isinstance(planes, list) and planes:
        return planes
    # Legacy flat fit without planes[] cannot drive geometry reduction unless abcd/normal present.
    try:
        plane = plane_from_json(fit)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            f"{group_label}: fit has no planes[] with normal/d "
            "(re-Fit and save, or use a project with fit.planes entries)"
        ) from e
    return [{
        "plane_index": 0,
        **plane_to_json(plane),
        "status": fit.get("status"),
        "mad_sigma_mm": fit.get("mad_sigma_mm"),
        "threshold_mm": fit.get("threshold_mm"),
        "reasons": fit.get("reasons", []),
        "bimodal": fit.get("bimodal", False),
        "n_points": fit.get("n_points"),
    }]


def load_fitted_plane(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
    plane_index: int = 0,
) -> FittedPlane:
    """Resolve one fitted plane by group name or id.

    Default ``plane_index=0`` selects the dominant / only plane in a group.
    """
    if (name is None) == (group_id is None):
        raise ValueError("provide exactly one of name= or group_id=")

    docs = load_group_docs(project_dir)
    if name is not None:
        matches = [d for d in docs if str(d.get("name", "")) == name]
        if not matches:
            known = [str(d.get("name", f"G{d['group_id']}")) for d in docs]
            raise KeyError(f"no group named {name!r} (known: {known})")
        if len(matches) > 1:
            raise ValueError(f"multiple groups named {name!r}; use group_id=")
        doc = matches[0]
    else:
        matches = [d for d in docs if int(d["group_id"]) == int(group_id)]
        if not matches:
            raise KeyError(f"no group_id={group_id}")
        doc = matches[0]

    label = f"group {doc.get('name', doc['group_id'])!r}"
    planes = _planes_from_fit(doc.get("fit"), group_label=label)
    try:
        entry = next(p for p in planes if int(p.get("plane_index", 0)) == int(plane_index))
    except StopIteration as e:
        indices = [int(p.get("plane_index", 0)) for p in planes]
        raise KeyError(
            f"{label}: no plane_index={plane_index} (have {indices})"
        ) from e
    try:
        plane = plane_from_json(entry)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{label} plane {plane_index}: missing normal/d (or abcd)") from e

    quality = {
        "status": entry.get("status"),
        "mad_sigma_mm": entry.get("mad_sigma_mm"),
        "threshold_mm": entry.get("threshold_mm"),
        "reasons": entry.get("reasons", []),
        "bimodal": entry.get("bimodal", False),
        "n_points": entry.get("n_points"),
    }
    return FittedPlane(
        group_id=int(doc["group_id"]),
        group_name=str(doc.get("name", f"G{doc['group_id']}")),
        plane_index=int(plane_index),
        plane=plane,
        quality=quality,
    )


def _resolve_group_doc(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
) -> dict:
    if (name is None) == (group_id is None):
        raise ValueError("provide exactly one of name= or group_id=")
    docs = load_group_docs(project_dir)
    if name is not None:
        matches = [d for d in docs if str(d.get("name", "")) == name]
        if not matches:
            known = [str(d.get("name", f"G{d['group_id']}")) for d in docs]
            raise KeyError(f"no group named {name!r} (known: {known})")
        if len(matches) > 1:
            raise ValueError(f"multiple groups named {name!r}; use group_id=")
        return matches[0]
    matches = [d for d in docs if int(d["group_id"]) == int(group_id)]
    if not matches:
        raise KeyError(f"no group_id={group_id}")
    return matches[0]


def load_fitted_cylinder(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
    cylinder_index: int = 0,
) -> FittedCylinder:
    """Resolve one fitted cylinder by group name or id."""
    doc = _resolve_group_doc(project_dir, name=name, group_id=group_id)
    label = f"group {doc.get('name', doc['group_id'])!r}"
    fit = doc.get("fit") or {}
    cylinders = fit.get("cylinders")
    if not isinstance(cylinders, list) or not cylinders:
        raise ValueError(f"{label}: no fit.cylinders[]; run cylinder Fit then save")
    try:
        entry = next(
            c for c in cylinders if int(c.get("cylinder_index", 0)) == int(cylinder_index)
        )
    except StopIteration as e:
        indices = [int(c.get("cylinder_index", 0)) for c in cylinders]
        raise KeyError(
            f"{label}: no cylinder_index={cylinder_index} (have {indices})"
        ) from e
    cyl = cylinder_from_json(entry)
    quality = {
        "status": entry.get("status"),
        "mad_sigma_mm": entry.get("mad_sigma_mm"),
        "threshold_mm": entry.get("threshold_mm"),
        "reasons": entry.get("reasons", []),
        "n_points": entry.get("n_points"),
        "diameter_fixed": bool(entry.get("diameter_fixed", False)),
    }
    return FittedCylinder(
        group_id=int(doc["group_id"]),
        group_name=str(doc.get("name", f"G{doc['group_id']}")),
        cylinder_index=int(cylinder_index),
        cylinder=cyl,
        quality=quality,
    )


def load_fitted_circle(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
    circle_index: int = 0,
) -> FittedCircle:
    """Resolve one fitted circle by group name or id."""
    doc = _resolve_group_doc(project_dir, name=name, group_id=group_id)
    label = f"group {doc.get('name', doc['group_id'])!r}"
    fit = doc.get("fit") or {}
    circles = fit.get("circles")
    if not isinstance(circles, list) or not circles:
        raise ValueError(f"{label}: no fit.circles[]; run circle Fit then save")
    try:
        entry = next(
            c for c in circles if int(c.get("circle_index", 0)) == int(circle_index)
        )
    except StopIteration as e:
        indices = [int(c.get("circle_index", 0)) for c in circles]
        raise KeyError(
            f"{label}: no circle_index={circle_index} (have {indices})"
        ) from e
    cir = circle_from_json(entry)
    quality = {
        "status": entry.get("status"),
        "mad_sigma_mm": entry.get("mad_sigma_mm"),
        "threshold_mm": entry.get("threshold_mm"),
        "reasons": entry.get("reasons", []),
        "n_points": entry.get("n_points"),
        "diameter_fixed": bool(entry.get("diameter_fixed", False)),
        "center_sigma_mm": entry.get("center_sigma_mm"),
        "normal_offset_mm": entry.get("normal_offset_mm"),
    }
    return FittedCircle(
        group_id=int(doc["group_id"]),
        group_name=str(doc.get("name", f"G{doc['group_id']}")),
        circle_index=int(circle_index),
        circle=cir,
        quality=quality,
    )
