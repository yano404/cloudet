"""Schemas and adapters for project records at the filesystem boundary."""

from __future__ import annotations

from pathlib import Path

from cloudet.data.adjustment_ids import require_adjustment_id

from cloudet.data.files import read_json, write_json_atomic
from cloudet.data.record_validation import (
    require_current_registration_fields, require_current_setting_fields, validate_record_payload,
)
from cloudet.data.records import RecordFormat, UnsupportedRecord, read_record, write_record
from cloudet.data.schema import require_recipe_version


def _as_body(payload):
    body = {key: value for key, value in payload.items() if key not in ("version", "units")}
    if "units" in payload and payload["units"] != "mm":
        body["legacy_units"] = payload["units"]
    return body


_COORDINATES = {"xyz": "xyz_mm", "face_xyz": "face_xyz_mm", "xyz_detect": "detect_xyz_mm",
                "covariance": "covariance_mm2", "normal": "normal_xyz"}


def _named_fields(row, keys, reverse):
    if reverse:
        keys = {stored: domain for domain, stored in keys.items()}
    return {keys.get(key, key): value for key, value in row.items()}


def _coordinate_row(row, *, reverse):
    return _named_fields(row, _COORDINATES, reverse)


_PRIMITIVE_FIELDS = {"normal": "normal_xyz", "d": "offset_mm", "point": "point_xyz_mm",
                     "center": "centre_xyz_mm", "xyz": "xyz_mm", "direction": "direction_xyz"}


def _mark_geometry(payload, reverse):
    result = _named_fields(payload, {"coarse_plane": "coarse_plane_normal_xyz_offset_mm", "clicked": "picked_xyz_mm"},
                           reverse)
    fit = result.get("fit")
    if isinstance(fit, dict):
        result["fit"] = dict(fit)
        for name in ("planes", "circles"):
            if isinstance(fit.get(name), list):
                result["fit"][name] = [_named_fields(row, _PRIMITIVE_FIELDS, reverse)
                                       if isinstance(row, dict) else row for row in fit[name]]
        if isinstance(fit.get("plane"), dict):
            result["fit"]["plane"] = _named_fields(fit["plane"], _PRIMITIVE_FIELDS, reverse)
    return result


def _geometry_coordinates(payload, reverse):
    result = dict(payload)
    for key in ("planes", "lines", "points"):
        if isinstance(result.get(key), dict):
            result[key] = {name: _named_fields(row, _PRIMITIVE_FIELDS, reverse) if isinstance(row, dict) else row
                           for name, row in result[key].items()}
    if isinstance(result.get("aligned"), dict):
        result["aligned"] = _geometry_coordinates(result["aligned"], reverse)
    return result


_AXES = {
    "cloudet.markers": "scan_export_xyz",
    "cloudet.mark_group": "scan_export_xyz_planes_normal_xyz_offset_mm",
    "cloudet.mark_plane": "scan_export_xyz_plane_normal_xyz_offset_mm",
    "cloudet.geometry": "survey_xyz_and_aligned_xyz_in_aligned_section",
    "cloudet.overlap_index": "scan_export_xyz",
    "cloudet.photogrammetry_matches": "photogrammetry_xyz_and_registration_xyz",
    "cloudet.photogrammetry": "photogrammetry_xyz",
    "cloudet.reference_points": "observation_scan_export_xyz_or_reference_world_xyz",
    "cloudet.transforms": "row_major_4x4_column_vectors_scan_export_xyz_mm_to_registration_xyz_mm",
}


def _coordinates(payload, name, *, reverse=False):
    result = dict(payload)
    if name in ("cloudet.mark_group", "cloudet.mark_plane"):
        result = _mark_geometry(result, reverse)
    elif name == "cloudet.geometry":
        result = _geometry_coordinates(result, reverse)
    if reverse:
        result.pop("coordinate_convention", None)
    elif name in _AXES:
        result.setdefault("coordinate_convention", _AXES[name])
    if name in ("cloudet.markers", "cloudet.photogrammetry"):
        keys = ("observations", "retired_stickers") if name == "cloudet.markers" else ("points",)
        for key in keys:
            if isinstance(result.get(key), list):
                result[key] = [_coordinate_row(row, reverse=reverse) if isinstance(row, dict) else row for row in result[key]]
    elif name == "cloudet.reference_points" and isinstance(result.get("points"), list):
        points = []
        for point in result["points"]:
            row = dict(point)
            if isinstance(row.get("world"), dict):
                row["world"] = _coordinate_row(row["world"], reverse=reverse)
            if isinstance(row.get("observations"), list):
                row["observations"] = [_coordinate_row(observation, reverse=reverse)
                                       for observation in row["observations"]]
            points.append(row)
        result["points"] = points
    return result


_PAYLOAD_VERSIONS: dict[str, tuple[int, ...]] = {}


def _payload_body(name, payload):
    body = _as_body(payload)
    if name == "cloudet.recipe":
        body["recipe_version"] = payload.get("version", 2)
    elif name == "cloudet.markers":
        body["observation_version"] = payload.get("version", MARKERS.version)
    return _coordinates(body, name)


def _schema(name, version, versions=None):
    name = f"cloudet.{name}"
    accepted = versions or (version,)
    _PAYLOAD_VERSIONS[name] = accepted
    return RecordFormat(name, version)


SETTINGS = _schema("settings", 1)
MANIFEST = _schema("scan_manifest", 1)
SCANS = _schema("scans", 1)
GROUP = _schema("mark_group", 2, (1, 2))
MARK_PLANE = _schema("mark_plane", 1)
MARK_PLANE_CONVERSION = _schema("mark_plane_conversion", 1)
MARKERS = _schema("markers", 3, (1, 2, 3))
PHOTOGRAMMETRY = _schema("photogrammetry", 1)
MATCHES = _schema("photogrammetry_matches", 1)
TRANSFORMS = _schema("transforms", 1)
EDGES = _schema("overlap_index", 1)
EXCLUSIONS = _schema("excluded_overlaps", 1)
CHECK = _schema("leave_one_out", 1)
REFERENCES = _schema("reference_points", 1)
OBJECTS = _schema("objects", 1)
SOLUTION = _schema("solution", 1)
SOLUTION_NAMES = _schema("solution_names", 1)
RECIPE = _schema("recipe", 3, (1, 2, 3))
GEOMETRY = _schema("geometry", 2, (1, 2))
EXPORT_PENDING = _schema("sticker_export_pending", 1)
PRESENCE = _schema("project_presence", 1)
COMPLETE = _schema("registration_previous", 1)

# These codecs are used at the boundary. Computations still receive their domain
# data, with the same counters, names and orientation conventions as before.
_UNITLESS = {EXCLUSIONS.name, CHECK.name, SOLUTION.name, SOLUTION_NAMES.name,
             COMPLETE.name, PRESENCE.name, EXPORT_PENDING.name}


def validate_payload(path: Path, kind: RecordFormat, contents: dict, *, units: str = "mm", version: int | None = None) -> dict:
    """Decode and validate canonical values before use or publication."""
    body = dict(contents)
    version = kind.version if version is None else version
    if kind is RECIPE:
        version = body.pop("recipe_version", version)
    elif kind is MARKERS:
        version = body.pop("observation_version", version)
    if kind not in (COMPLETE, EXPORT_PENDING, PRESENCE):
        body["version"] = version
    if kind.name not in _UNITLESS:
        body["units"] = body.pop("legacy_units", units)
    expected = _AXES.get(kind.name)
    if expected is not None and body.get("coordinate_convention") != expected:
        raise ValueError(f"{path}: unsupported coordinate convention (expected {expected})")
    payload = _coordinates(body, kind.name, reverse=True)
    try:
        validate_record_payload(kind.name, payload)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return payload


def load_payload(path: Path, kind: RecordFormat, *, contents: bytes | None = None) -> dict:
    """Read a project record and check its domain values."""
    document = read_record(path, kind, contents=contents)
    payload = validate_payload(path, kind, document["body"], units=document["units"], version=document["version"])
    _require_current_values(path, kind, payload)
    return payload


def _require_current_values(path, kind, payload):
    if kind is SETTINGS:
        require_current_setting_fields(payload)
    if kind is TRANSFORMS:
        require_current_registration_fields(payload.get("params") or {})
    if kind in (TRANSFORMS, SOLUTION):
        require_adjustment_id(payload.get("adjustment_id"), path.name)
    if kind is MARKERS and payload["version"] != MARKERS.version:
        raise UnsupportedRecord(f"{path.name}: convert the observation version with cloudet migrate.")
    if kind is RECIPE:
        try:
            require_recipe_version(payload["version"])
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    if kind is EDGES:
        require_overlap_cloud_receipts(payload)
    if kind is SCANS:
        links = payload.get("scans", ())
    elif kind is MARKERS:
        links = payload.get("observations", ())
    elif kind is REFERENCES:
        links = (row for point in payload.get("points", ()) for row in point.get("observations", ()))
    else:
        return
    if any(row.get("position", "") != "" for row in links):
        raise UnsupportedRecord(f"{path.name}: positions still use names. Run cloudet migrate to assign position IDs.")


class OverlapSourcesNeedConversion(UnsupportedRecord):
    """The saved overlap sources must be verified before reading the pairs."""


def require_overlap_cloud_receipts(payload):
    """Refuse overlap indices that identify their point files by path and time."""
    sources = payload.get("scans", {})
    if any(isinstance(source, dict) and "mtime_ns" in source for source in sources.values()):
        raise OverlapSourcesNeedConversion("Run cloudet migrate to verify and convert the saved overlaps.")


def payload_versions(kind: RecordFormat) -> tuple[int, ...]:
    """Return the domain payload versions represented by this record format."""
    return _PAYLOAD_VERSIONS.get(kind.name, ())


def encode_payload(kind: RecordFormat, doc: dict) -> dict:
    """Encode a payload's body using its coordinate convention and field names."""
    original_version = doc.get("version", kind.version)
    if kind is RECIPE:
        require_recipe_version(original_version)
    elif original_version not in payload_versions(kind):
        raise ValueError(f"{kind.name}: unsupported payload version {original_version!r}")
    return _payload_body(kind.name, doc)


def store_payload(path: Path, kind: RecordFormat, doc: dict, *, root=None, inputs=(),
                  backup_previous=False) -> Path:
    """Validate a payload and publish its record under the project writer lock."""
    body = encode_payload(kind, doc)
    payload = validate_payload(path, kind, body)
    _require_current_values(path, kind, payload)
    return write_record(path, kind, body, root=root, inputs=inputs, backup_previous=backup_previous)


def cache_document(name: str, version: int, data: dict) -> dict:
    """A compact header for regenerable data and its inputs."""
    source = {key: data[key] for key in ("content_sha1", "size_bytes", "source") if key in data}
    conditions = {key: val for key, val in data.items() if key not in source}
    return {"format": f"cloudet.cache.{name}", "version": version, "source": source, "conditions": conditions}


def store_cache(path: Path, name: str, version: int, data: dict, *, indent=2, sort_keys=False, newline=True) -> Path:
    """Replace one cache header using the requested JSON layout."""
    return write_json_atomic(path, cache_document(name, version, data),
                             indent=indent, sort_keys=sort_keys, newline=newline)


def load_cache(path: Path, name: str, version: int) -> dict:
    """Read a cache header and check its format and version."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: invalid cache")
    if "format" not in data:
        return data  # interpreted and checked by the existing fingerprint validator
    if (data["format"] != f"cloudet.cache.{name}" or data.get("version") != version
            or not all(isinstance(data.get(key), dict) for key in ("source", "conditions"))):
        raise ValueError(f"{path.name}: cache version is unsupported")
    return {**data["source"], **data["conditions"]}
