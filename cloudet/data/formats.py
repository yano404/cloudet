"""Schemas and adapters for project records at the filesystem boundary."""

from __future__ import annotations

from pathlib import Path

from cloudet.data.adjustment_ids import require_adjustment_id
from cloudet.data.catalogue_record_rules import require_current_catalogue_edits
from cloudet.data.files import read_json, write_json_atomic
from cloudet.data.record_validation import (
    require_current_registration_fields, require_current_setting_fields, require_marker_value_types,
    require_photo_record_fields, require_photo_value_types, validate_record_payload,
)
from cloudet.data.records import InvalidRecord, RecordFormat, UnsupportedRecord, read_record, write_record
from cloudet.data.schema import (
    MULTISCAN_RECIPE_VERSION, RECIPE_VERSION, require_current_recipe_fields, require_recipe_version,
)


def _as_body(payload):
    return {key: value for key, value in payload.items() if key not in ("version", "units")}


_COORDINATES = {"xyz": "xyz_mm", "face_xyz": "face_xyz_mm", "xyz_detect": "detect_xyz_mm",
                "covariance": "covariance_mm2", "normal": "normal_xyz"}


def _named_fields(row, keys, reverse):
    if reverse:
        keys = {stored: domain for domain, stored in keys.items()}
    return {keys.get(key, key): value for key, value in row.items()}


def _coordinate_row(row, *, reverse):
    return _named_fields(row, _COORDINATES, reverse)


def _require_distinct_marker_coordinates(path, payload):
    for name in ("observations", "retired_stickers"):
        rows = payload.get(name, ())
        if not isinstance(rows, (list, tuple)):
            continue  # The record validator reports the malformed collection.
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue  # The record validator reports the malformed reading.
            for domain, stored in _COORDINATES.items():
                if domain in row and stored in row:
                    raise UnsupportedRecord(f"{path}: {name}[{index}] contains both {domain!r} and {stored!r}")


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
    if name == "cloudet.mark_plane":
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


def _payload_body(name, payload):
    body = _as_body(payload)
    if name == "cloudet.recipe":
        body["recipe_version"] = payload.get("version", RECIPE_VERSION)
    elif name == "cloudet.markers":
        body["observation_version"] = payload.get("version", MARKERS.version)
    return _coordinates(body, name)


def _schema(name, version):
    return RecordFormat(f"cloudet.{name}", version, header_metadata_only=True)


SETTINGS = _schema("settings", 1)
MANIFEST = _schema("scan_manifest", 1)
SCANS = _schema("scans", 1)
MARK_PLANE = _schema("mark_plane", 1)
MARKERS = _schema("markers", 3)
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
RECIPE = _schema("recipe", MULTISCAN_RECIPE_VERSION)
EXPORT_PENDING = _schema("sticker_export_pending", 1)
PRESENCE = _schema("project_presence", 1)
COMPLETE = _schema("registration_previous", 1)

# These codecs are used at the boundary. Computations still receive their domain
# data, with the same counters, names and orientation conventions as before.
_UNITLESS = {EXCLUSIONS.name, CHECK.name, SOLUTION.name, SOLUTION_NAMES.name,
             COMPLETE.name, PRESENCE.name, EXPORT_PENDING.name}


def _require_current_marker_version(path, version):
    if type(version) is not int:
        raise InvalidRecord(f"{path.name}: expected an integer observation version.")
    if version != MARKERS.version:
        raise UnsupportedRecord(f"{path.name}: unsupported marker observation version.")


def _validate_payload(path: Path, kind: RecordFormat, contents: dict) -> dict:
    """Decode and validate canonical values before use or publication."""
    body = dict(contents)
    version = kind.version
    if kind is RECIPE:
        if "recipe_version" not in body:
            raise UnsupportedRecord(f"{path.name}: the saved recipe has no recipe_version.")
        version = body.pop("recipe_version")
    elif kind is MARKERS:
        _require_current_marker_version(path, body.pop("observation_version", version))
    if kind not in (COMPLETE, EXPORT_PENDING, PRESENCE):
        body["version"] = version
    if kind.name not in _UNITLESS:
        body["units"] = "mm"
    expected = _AXES.get(kind.name)
    if expected is not None and body.get("coordinate_convention") != expected:
        raise ValueError(f"{path}: unsupported coordinate convention (expected {expected})")
    if kind is MARKERS:
        _require_distinct_marker_coordinates(path, body)
    payload = _coordinates(body, kind.name, reverse=True)
    try:
        if kind is MARKERS:
            require_marker_value_types(payload)
        elif kind is PHOTOGRAMMETRY:
            require_photo_value_types(payload)
        validate_record_payload(kind.name, payload)
    except UnsupportedRecord as error:
        raise UnsupportedRecord(f"{path}: {error}") from error
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return payload


def load_payload(path: Path, kind: RecordFormat, *, contents: bytes | None = None) -> dict:
    """Read a project record and check its domain values."""
    _, payload = read_validated_record(path, kind, contents=contents)
    return payload


def read_validated_record(path: Path, kind: RecordFormat, *, contents: bytes | None = None) -> tuple[dict, dict]:
    """Read one current envelope and return it alongside its decoded values."""
    document = read_record(path, kind, contents=contents)
    return document, validate_current_payload(path, kind, document)


def validate_current_payload(path: Path, kind: RecordFormat, document: dict) -> dict:
    """Decode current domain values from a record whose envelope has been checked."""
    if kind is PHOTOGRAMMETRY:
        require_photo_record_fields(path, document["body"], stored=True)
    payload = _validate_payload(path, kind, document["body"])
    _require_current_values(path, kind, payload)
    return payload


def _require_current_values(path, kind, payload):
    if kind is OBJECTS:
        require_current_catalogue_edits(payload.get("edits"))
    if kind is SETTINGS:
        require_current_setting_fields(payload)
    if kind is TRANSFORMS:
        require_current_registration_fields(payload.get("params") or {})
    if kind in (TRANSFORMS, SOLUTION):
        require_adjustment_id(payload.get("adjustment_id"), path.name)
    if kind is RECIPE:
        try:
            require_recipe_version(payload["version"])
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        require_current_recipe_fields(payload)
    if kind is EDGES:
        require_overlap_cloud_receipts(payload)


class UnsupportedOverlapSources(UnsupportedRecord):
    """The saved overlap sources must be verified before reading the pairs."""


def require_overlap_cloud_receipts(payload):
    """Refuse overlap indices that identify their point files by path and time."""
    sources = payload.get("scans", {})
    if any(isinstance(source, dict) and "mtime_ns" in source for source in sources.values()):
        raise UnsupportedOverlapSources("The saved overlaps use an unsupported source format.")


def payload_versions(kind: RecordFormat) -> tuple[int, ...]:
    """Return the domain payload versions represented by this record format."""
    return (RECIPE_VERSION, MULTISCAN_RECIPE_VERSION) if kind is RECIPE else (kind.version,)


def encode_payload(kind: RecordFormat, doc: dict) -> dict:
    """Encode a payload's body using its coordinate convention and field names."""
    if doc.get("units", "mm") != "mm" or "legacy_units" in doc:
        raise UnsupportedRecord(f"{kind.name}: project records require mm units in the record header.")
    original_version = doc.get("version", kind.version)
    if kind is RECIPE:
        require_recipe_version(original_version)
    elif type(original_version) is not int or original_version not in payload_versions(kind):
        raise ValueError(f"{kind.name}: unsupported payload version {original_version!r}")
    return _payload_body(kind.name, doc)


def store_payload(path: Path, kind: RecordFormat, doc: dict, *, root=None, inputs=(),
                  backup_previous=False) -> Path:
    """Validate a payload and publish its record under the project writer lock."""
    if kind is PHOTOGRAMMETRY:
        require_photo_record_fields(path, doc, stored=False)
    if kind is MARKERS:
        _require_current_marker_version(path, doc.get("version", MARKERS.version))
        _require_current_marker_version(path, doc.get("observation_version", MARKERS.version))
        _require_distinct_marker_coordinates(path, doc)
        doc = {**doc, "version": MARKERS.version}
        doc.pop("observation_version", None)
    body = encode_payload(kind, doc)
    payload = _validate_payload(path, kind, body)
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
    source, conditions = data.get("source"), data.get("conditions")
    saved_version = data.get("version")
    if (data.get("format") != f"cloudet.cache.{name}" or type(saved_version) is not int or saved_version != version
            or not isinstance(source, dict) or not isinstance(conditions, dict) or source.keys() & conditions.keys()):
        raise ValueError(f"{path.name}: cache version is unsupported")
    return {**source, **conditions}
