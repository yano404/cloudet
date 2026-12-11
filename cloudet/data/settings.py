"""Read and save project settings and their defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import ClassVar
from pathlib import Path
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
from cloudet.core.circular_feature import CircularFeatureParams
from cloudet.data.name_rules import NameRules
from cloudet.data.rules import RuleValues
from cloudet.data.formats import SETTINGS, load_payload, store_payload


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
    # IDs of objects whose photogrammetry points are left out of Adjust.
    photogrammetry_exclude: tuple[str, ...] = ()
    # Former group names that could not be mapped to one object.
    unmapped_photogrammetry_groups: tuple[str, ...] = ()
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


def resolved_registration_fields(root, values, *, warn=print):
    """Read object IDs, or migrate former photogrammetry groups once at the settings boundary."""
    data = registration_fields(values)
    key = "photogrammetry_exclude"
    warning_key = "unmapped_photogrammetry_groups"
    raw = data.get(key, ())
    unresolved = data.get(warning_key, ())
    if isinstance(raw, str):
        from cloudet.data.photo_exclusions import migrate_photo_groups

        groups = tuple(dict.fromkeys(item.strip() for item in raw.split(",") if item.strip()))
        raw, unresolved = migrate_photo_groups(root, groups)
    for name, items in ((key, raw), (warning_key, unresolved)):
        if not isinstance(items, (list, tuple)) or any(not isinstance(item, str) or not item for item in items):
            raise ValueError(f"settings.registration.{name}: expected a list of non-empty names")
        data[name] = tuple(dict.fromkeys(items))
    if data[warning_key]:
        warn("Photogrammetry exclusion could not be mapped to an object: " + ", ".join(data[warning_key]))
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
    settings_from_document(doc, root=path.parent, warn=lambda _message: None)
    return store_payload(path, kind, doc)


SETTINGS_SECTIONS = ("detection", "view", "features", "registration", "markers", "name_rules", "rules")

# A former single switch supplies both defaults until either independent value is written.
_STICKER_HOLD_FIELDS = frozenset({"hold_sticker_normal", "hold_sticker_tangent"})


def _write_settings_fields(section, stored, changed, values):
    serialized = asdict(values)
    keys = set(changed)
    if (section == "registration" and keys & _STICKER_HOLD_FIELDS and "hold_sticker_sigma" in stored
            and not _STICKER_HOLD_FIELDS & stored.keys()):
        keys.update(_STICKER_HOLD_FIELDS)
    if section == "rules" and "same_plane_mm" in keys and "pick_same_face_mm" not in stored:
        # Changing the Review distance must preserve the inherited Measure distance.
        keys.add("pick_same_face_mm")
    stored.update({key: serialized[key] for key in serialized if key in keys})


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
                _write_settings_fields(sec, document.setdefault(sec, {}), changed, out[sec])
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
    return settings_from_document(load_payload(path, SETTINGS), root=path.parent, warn=warn)


def settings_from_document(doc: dict, *, root=None, warn=print) -> CloudetSettings:
    """Validate settings against the same domain on read and before a save."""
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
    # Settings written before Mark was restricted to planar fits.
    det_raw.pop("cylinder_shell_half_width_mm", None)
    det_raw.pop("cylinder_axial_half_length_mm", None)
    # Legacy: compute_backend lived under view; prefer detection if both exist.
    legacy_compute = view_raw.pop("compute_backend", None)
    if "compute_backend" not in det_raw and legacy_compute is not None:
        det_raw["compute_backend"] = legacy_compute

    detection = build(PickParams, "detection", det_raw)
    if detection.ransac_backend == "numpy":
        detection = replace(detection, ransac_backend="seeded")

    reg_raw = resolved_registration_fields(root, doc.get("registration", {}), warn=warn)
    # Legacy: one switch held both parts of the sticker noise (ignored once
    # either new key is there: a file written since has both).
    old_hold = reg_raw.pop("hold_sticker_sigma", None)
    if old_hold is not None and not _STICKER_HOLD_FIELDS & reg_raw.keys():
        validate_settings_values("registration", {"hold_sticker_sigma": old_hold}, {"hold_sticker_sigma": True})
        reg_raw.update(dict.fromkeys(_STICKER_HOLD_FIELDS, old_hold))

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
