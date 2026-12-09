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
                           see cloudet.register)
      registration/        markers.json (marker observations, input);
                           later transforms.json (output)
      cache/               optional VoxelHashGrid / display-downsample
                           acceleration (not required to reload groups;
                           rebuilt if missing or stale)
      groups/                  see cloudet.data.group_files
        group_000.json            metadata + fit summary; names the files below
        group_000_s3.ply          points, double precision (s3: the generation)
        group_000_s3_indices.npy  indices into the source cloud (plain npy)
        group_000_s3_p0_indices.npy   optional: inliers used to fit plane p0
        group_000_s3_cyl0_indices.npy optional: inliers used to fit cylinder 0
        group_000_s3_cir0_indices.npy optional: inliers used to fit circle 0

Reproducibility rule: everything needed to interpret the groups is baked
into manifest.json / group json at save time; nothing depends on the
mutable settings file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import ClassVar
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import cloudet
from cloudet.data.files import project_writer
from cloudet.data.record_validation import validate_settings_values
from cloudet.data.constants import (
    FACE_GAP_BLOCK_MM,
    FACE_GAP_SURFACE_SIGMA_MM,
    FACE_SIGMA_MM,
    ICP_BLOCK_MM,
    ICP_MIN_BLOCKS,
    ICP_MIN_INLIERS,
    ICP_SHARED_SIGMA_MM,
    MIN_OVERLAP_POINTS,
    OVERLAP_RADIUS_MM,
    PHOTO_MATCH_MM,
    STICKER_CENTRE_WARNING_MM,
)
from cloudet.core.picking import PickParams
from cloudet.core.circle import Circle
from cloudet.core.circular_feature import CircularFeatureParams
from cloudet.core.cylinder import Cylinder
from cloudet.core.plane import Plane
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.name_rules import NameRules
from cloudet.data.rules import RuleValues
from cloudet.data.schema import (
    circle_from_json,
    circle_to_json,
    cylinder_from_json,
    cylinder_to_json,
    plane_from_json,
    plane_to_json,
)
from cloudet.data.group_files import (
    GroupFiles,
    GroupWriter,
    recover,
    scan_group_docs,
    scan_group_files,
    warn_unreadable,
)
from cloudet.data.formats import MANIFEST, SETTINGS, load_payload, store_payload

__all__ = [
    "SourceInfo",
    "CloudetSettings",
    "MarkerSettings",
    "RegistrationParams",
    "FittedPlane",
    "FittedCylinder",
    "FittedCircle",
    "stage_group",
    "save_manifest",
    "load_manifest",
    "load_group_indices",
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
    """Settings of :mod:`cloudet.register.run` (mm).

    ICP edges (cached; changing these recomputes them): ``voxel_mm`` thinning
    of each scan, ``overlap_mm`` ICP correspondence radius (also the overlap
    test), ``min_overlap_points`` estimated overlap below which a pair is not
    tried, ``icp_block_mm`` block size of the correlated-residual information,
    ``max_iterations``. Applied at adjustment time: ``icp_shared_sigma_mm`` (error shared by a whole overlap; 0 = none), edge acceptance
    (``min_blocks``, ``min_inliers``), variance component estimation, the
    a-priori sticker noise along the face normal ``sticker_sigma_normal_mm``
    and in the face ``sticker_sigma_tangent_mm`` (the one source of it:
    markers.json does not keep it for stickers; the starting point of
    variance component estimation), and whether estimation leaves either part as
    given (``hold_sticker_normal``, ``hold_sticker_tangent``; with both, also
    stickers without a normal), which kinds of observation are used (``use_cones``,
    ``use_stickers``, ``use_edges``, ``use_photogrammetry``), the reference frame (``reference``), and the
    photogrammetry settings below. The
    sticker defaults were estimated from 27 stickers
    seen by several scans with cones and edges (2026-11).
    """

    voxel_mm: float = 2.0
    overlap_mm: float = OVERLAP_RADIUS_MM
    min_overlap_points: int = MIN_OVERLAP_POINTS
    icp_block_mm: float = ICP_BLOCK_MM
    max_iterations: int = 60
    icp_shared_sigma_mm: float = ICP_SHARED_SIGMA_MM
    face_gap_surface_sigma_mm: float = FACE_GAP_SURFACE_SIGMA_MM
    face_gap_block_mm: float = FACE_GAP_BLOCK_MM
    face_sigma_mm: float = FACE_SIGMA_MM  # default for unnamed faces in the original Measure
    min_blocks: int = ICP_MIN_BLOCKS
    min_inliers: int = ICP_MIN_INLIERS
    variance_components: bool = True
    sticker_sigma_normal_mm: float = 0.10
    sticker_sigma_tangent_mm: float = 0.21
    hold_sticker_normal: bool = False
    hold_sticker_tangent: bool = False
    # The kinds of observation Adjust uses (to see which pulls the registration): cones (and
    # other non-sticker markers), stickers, ICP edges; photogrammetry below. A kind left out
    # gets no variance factor.
    use_cones: bool = True
    cone_position_shifts: ClassVar[bool] = False
    use_stickers: bool = True
    use_edges: bool = True
    # Photogrammetry (registration/photogrammetry.json, matched in
    # photogrammetry_matches.json): used when both files are there.
    use_photogrammetry: bool = True
    photogrammetry_sigma_mm: float = 0.2  # per coordinate, for points without a sigma of their own
    photogrammetry_fixed_scale: bool = False  # hold its scale at 1 (same units as the scans)
    hold_photogrammetry: bool = False  # variance components leave its noise as given
    # Photogrammetry point groups left out of Adjust, by detector (the name's head less its face letter:
    # "ZBOX,ZFR"); empty: every point used (D88).
    photogrammetry_exclude: str = ""
    photogrammetry_match_mm: float = PHOTO_MATCH_MM  # a point and a sticker farther apart are not paired
    photogrammetry_units: str = "mm"  # of the coordinates in an imported CSV
    # The reference frame: "" the scan scans.json marks fixed, a scan id (that scan fixed), or
    # "photogrammetry" (no scan fixed; the photogrammetry frame, its similarity held at the identity).
    reference: str = ""


@dataclass(frozen=True)
class PositionRegistrationParams(RegistrationParams):
    """Settings with the new window's device-position controls.

    The legacy form creates a widget for every field of RegistrationParams.
    Keep that field list stable while making this setting persistent.
    """

    cone_position_shifts: bool = False


def registration_fields(values):
    """Translate an older settings or solution record to the current names."""
    data = dict(values)
    for old, names in (
        ("long_sigma_mm", ("icp_shared_sigma_mm", "face_gap_surface_sigma_mm", "face_sigma_mm")),
        ("block_mm", ("icp_block_mm", "face_gap_block_mm")),
    ):
        if old in data:
            value = data.pop(old)
            for name in names:
                data.setdefault(name, value)
    return data


def with_registration_changes(params: RegistrationParams, changes: dict) -> RegistrationParams:
    from dataclasses import replace

    if "cone_position_shifts" in changes and not isinstance(params, PositionRegistrationParams):
        return PositionRegistrationParams(**{**asdict(params), **changes})
    return replace(params, **changes)


@dataclass(frozen=True)
class MarkerSettings:
    """Storing marker circles (Fit marker, Detect): a new circle whose centre
    is within ``duplicate_mm`` of a marker circle of the same scan is the
    same sticker (asked: replace it, or add nothing). Detect's circles get
    their centre from the rim fit started there; one that moves more than
    ``rim_max_move_mm`` has landed on another edge and is not stored."""

    duplicate_mm: float = 1.0
    rim_max_move_mm: float = 1.0
    centre_warning_mm: float = STICKER_CENTRE_WARNING_MM


@dataclass
class CloudetSettings:
    detection: PickParams = PickParams()
    view: ViewSettings = None  # type: ignore[assignment]
    features: CircularFeatureParams = CircularFeatureParams()
    registration: RegistrationParams = RegistrationParams()
    markers: MarkerSettings = MarkerSettings()
    name_rules: NameRules = field(default_factory=NameRules)
    rules: RuleValues = RuleValues()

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
        "name_rules": asdict(settings.name_rules),
        "rules": asdict(settings.rules),
    }
    return _write_settings_document(path, doc)


def _write_settings_document(path, doc):
    kind = SETTINGS
    if "registration" in doc:
        doc["registration"] = registration_fields(doc["registration"])
    return store_payload(path, kind, doc)


SETTINGS_SECTIONS = ("detection", "view", "features", "registration", "markers", "name_rules", "rules")


def save_settings_changes(project_dir: str | Path, before: CloudetSettings, after: CloudetSettings,
                          warn=print, *, sections=None) -> CloudetSettings:
    """Put on settings.json, as it is now (read just before), only the fields that differ between ``before``
    and ``after`` (what this writer changed): two windows may have one project open, and what the other saved
    is kept. Returns what was written."""
    from dataclasses import fields, replace

    with project_writer(project_dir):
        now = load_settings(project_dir, warn=warn)
        path = Path(project_dir) / "settings.json"
        document = None
        if sections is not None:
            document = load_payload(path, SETTINGS) if path.exists() else {"version": 1, "units": "mm"}
        out = {}
        for sec in SETTINGS_SECTIONS:
            b, a, n = getattr(before, sec), getattr(after, sec), getattr(now, sec)
            changed = {f.name: getattr(a, f.name) for f in fields(a) if getattr(a, f.name) != getattr(b, f.name)}
            if sections is not None and sec not in sections:
                changed = {}
            for name, value in changed.items():
                latest = getattr(n, name, None)
                if latest != getattr(b, name, None) and latest != value:
                    raise ValueError(f"Settings changed while editing {sec}.{name}. Read them again before saving.")
            if sec == "registration":
                out[sec] = with_registration_changes(n, changed) if changed else n
            else:
                out[sec] = replace(n, **changed) if changed else n
            if document is not None and changed:
                serialized = asdict(out[sec])
                document.setdefault(sec, {}).update({key: serialized[key] for key in changed})
        merged = CloudetSettings(**out)
        if document is None:
            save_settings(project_dir, merged)
        else:
            _write_settings_document(path, document)
        return merged


def save_settings_sections(project_dir: str | Path, settings: CloudetSettings, sections, warn=print) -> Path:
    """Put the whole of ``sections`` of ``settings`` on settings.json as it is now (read just before); the other
    sections stay as the file has them (another window may have saved them)."""
    from dataclasses import replace

    with project_writer(project_dir):
        now = load_settings(project_dir, warn=warn)
        return save_settings(project_dir, replace(now, **{sec: getattr(settings, sec) for sec in sections}))


def load_settings(project_dir: str | Path, warn=print) -> CloudetSettings:
    path = Path(project_dir) / "settings.json"
    if not path.exists():
        return CloudetSettings()
    doc = load_payload(path, SETTINGS)
    if doc.get("version", 1) != 1:
        warn(f"settings version {doc.get('version')} is newer than supported (1)")

    from dataclasses import replace

    def build(cls, section: str, data: dict | None = None):
        raw = dict(data if data is not None else doc.get(section, {}))
        known = {f: raw[f] for f in cls.__dataclass_fields__ if f in raw}
        unknown = set(raw) - set(known)
        if unknown:
            warn(f"settings: ignoring unknown keys in [{section}]: {sorted(unknown)}")
        validate_settings_values(section, known, {name: field.default for name, field in cls.__dataclass_fields__.items()})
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

    reg_raw = registration_fields(doc.get("registration", {}))
    # Legacy: one switch held both parts of the sticker noise (ignored once
    # either new key is there: a file written since has both).
    old_hold = reg_raw.pop("hold_sticker_sigma", None)
    if old_hold is not None and not {"hold_sticker_normal", "hold_sticker_tangent"} & reg_raw.keys():
        validate_settings_values("registration", {"hold_sticker_sigma": old_hold}, {"hold_sticker_sigma": True})
        reg_raw["hold_sticker_normal"] = reg_raw["hold_sticker_tangent"] = old_hold

    rules_raw = dict(doc.get("rules", {}))
    if "same_plane_mm" in rules_raw:
        rules_raw.setdefault("pick_same_face_mm", rules_raw["same_plane_mm"])

    return CloudetSettings(
        detection=detection,
        view=build(ViewSettings, "view", view_raw),
        features=build(CircularFeatureParams, "features"),
        registration=build(PositionRegistrationParams if "cone_position_shifts" in reg_raw else RegistrationParams,
                           "registration", reg_raw),
        markers=build(MarkerSettings, "markers"),
        name_rules=NameRules.from_document(doc.get("name_rules", {})),
        rules=build(RuleValues, "rules", rules_raw),
    )


def save_manifest(
    project_dir: str | Path,
    source: SourceInfo,
    detection: PickParams,
    n_groups: int,
) -> Path:
    path = Path(project_dir) / "manifest.json"
    kind = MANIFEST
    doc = {
        "version": 1,
        "units": "mm",
        "source": asdict(source),
        "detection": asdict(detection),
        "n_groups": n_groups,
        "software": {"cloudet": cloudet.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return store_payload(path, kind, doc)


def load_manifest(project_dir: str | Path) -> dict | None:
    path = Path(project_dir) / "manifest.json"
    if not path.exists():
        return None
    return load_payload(path, MANIFEST)


def jsonable_fit_summary(fit_summary: dict | None) -> dict | None:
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


def stage_group(
    writer: GroupWriter,
    group_id: int,
    name: str,
    points: np.ndarray,
    indices: np.ndarray | None,
    coarse_plane: np.ndarray | None,
    clicked: np.ndarray | None,
    color: np.ndarray | None = None,
    detection: PickParams | None = None,
    fit_summary: dict | None = None,
) -> None:
    """Write one group's files through ``writer`` (its generation), the json last as
    ``.json.tmp``: :func:`cloudet.data.group_files.commit_groups` commits it.

    When ``fit_summary`` planes / cylinders / circles carry ``inlier_local``
    (indices into ``indices``) or ``inlier_source`` (indices into the source
    cloud), each entity's inliers are written too. File names are the
    writer's; names in ``fit_summary`` are not looked at.
    """
    if int(group_id) != writer.gid:
        raise ValueError(f"group {group_id} written through the writer of group {writer.gid}")
    ply = writer.create("ply")
    write_ply_xyz(ply, points)
    writer.done(ply)

    indices_name = None
    if indices is not None:
        path = writer.create("indices")
        with open(path, "wb") as f:
            np.save(f, np.asarray(indices, dtype=np.int64))
        writer.done(path)
        indices_name = path.name

    writer.write_json({
        "version": 1,
        "units": "mm",
        "group_id": int(group_id),
        "name": str(name),
        "num_points": int(len(points)),
        "ply_file": ply.name,
        "indices_file": indices_name,
        "coarse_plane": None if coarse_plane is None else np.asarray(coarse_plane).tolist(),
        "clicked": None if clicked is None else np.asarray(clicked).tolist(),
        "color": None if color is None else np.asarray(color).tolist(),
        "detection": None if detection is None else asdict(detection),
        "fit": _write_fit_inlier_files(writer, indices, fit_summary),
        "software": {"cloudet": cloudet.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })


def _group_files(project_dir: str | Path, group_id: int) -> GroupFiles | None:
    """The readable group ``group_id`` of ``project_dir`` (None: no such group; raises when unreadable)."""
    groups, bad = scan_group_files(Path(project_dir))
    for g in groups:
        if g.gid == int(group_id):
            return g
    if int(group_id) in bad:
        raise ValueError(bad[int(group_id)])
    return None


def load_group_indices(project_dir: str | Path, group_id: int, files: GroupFiles | None = None) -> np.ndarray | None:
    """The group's indices into the source cloud (None: written without them).
    ``files``: the group as already read (its json is not read again)."""
    files = files if files is not None else _group_files(project_dir, group_id)
    if files is None or files.indices is None:
        return None
    return np.load(files.indices)  # plain int64 npy, no pickle


def _load_inliers(project_dir, group_id: int, kind: str, index: int) -> np.ndarray | None:
    files = _group_files(project_dir, group_id)
    path = None if files is None else files.inliers.get((kind, int(index)))
    return None if path is None else np.load(path)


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


_ENTITY_KINDS = (("planes", "p", "plane_index"), ("cylinders", "cyl", "cylinder_index"),
                 ("circles", "cir", "circle_index"))


def _write_fit_inlier_files(writer: GroupWriter, group_indices: np.ndarray | None,
                            fit_summary: dict | None) -> dict | None:
    """Write each entity's inliers through ``writer``; return the JSON-safe fit naming them
    (``inlier_indices_file`` null for an entity without inliers)."""
    summary = jsonable_fit_summary(fit_summary)
    if not summary or not isinstance(summary, dict):
        return summary
    gidx = None if group_indices is None else np.asarray(group_indices, dtype=np.int64)
    raw = fit_summary or {}
    for kind, tok, index_key in _ENTITY_KINDS:
        entries = summary.get(kind)
        if not isinstance(entries, list):
            continue
        src_entries = list(raw.get(kind) or [])
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            idx_i = int(entry.get(index_key, i))
            src = src_entries[i] if i < len(src_entries) and isinstance(src_entries[i], dict) else {}
            idx = _source_inliers_from_entry(src, gidx, label=f"group {writer.gid} {tok}{idx_i}")
            entry.pop("inlier_n", None)
            if idx is None:
                entry["inlier_indices_file"] = None
                continue
            path = writer.create(tok, idx_i)
            with open(path, "wb") as f:
                np.save(f, idx)
            writer.done(path)
            entry["inlier_indices_file"] = path.name
            entry["inlier_n"] = int(len(idx))
            if "n_points" not in entry:
                entry["n_points"] = int(len(idx))
    return summary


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
    """The document of group ``group_id`` (None if there is none; raises when it is unreadable)."""
    files = _group_files(project_dir, group_id)
    return None if files is None else files.doc


def load_group_docs(project_dir: str | Path) -> list[dict]:
    """Readable group documents (sorted by group_id).

    Readability is decided once, in :func:`cloudet.data.group_files.scan_group_files`;
    unreadable groups are skipped with a warning, so one broken file does not
    stop registration, markers or the CLI.
    """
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
    files: GroupFiles | None = None,
) -> dict | None:
    """Restore ``fit`` (planes, cylinders, circles) from a saved group.

    Attaches each entity's inliers from the file its json names. Returns None
    when the group has no fit entities. An entity that cannot be read raises
    (the caller marks the whole group unreadable). ``files``: the group as
    already read (its json is not read again).
    """
    files = files if files is not None else _group_files(project_dir, group_id)
    if files is None:
        return None
    fit = files.doc.get("fit")
    if not isinstance(fit, dict):
        return None

    def _stored(kind: str, index: int) -> np.ndarray | None:
        path = files.inliers.get((kind, int(index)))
        return None if path is None else np.load(path)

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
            _attach_inliers(entry, _stored("planes", pi))
            planes.append(entry)

    cylinders: list[dict] = []
    for c in fit.get("cylinders") or []:
        cyl = cylinder_from_json(c)  # raises instead of dropping the cylinder
        entry = dict(c)
        entry.update(cylinder_to_json(cyl))
        ci = int(entry.get("cylinder_index", 0))
        _attach_inliers(entry, _stored("cylinders", ci))
        cylinders.append(entry)

    circles: list[dict] = []
    for c in fit.get("circles") or []:
        cir = circle_from_json(c)  # raises instead of dropping the circle
        entry = dict(c)
        entry.update(circle_to_json(cir))
        ci = int(entry.get("circle_index", 0))
        _attach_inliers(entry, _stored("circles", ci))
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
