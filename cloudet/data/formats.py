"""Schemas and adapters for project records at the filesystem boundary."""

from __future__ import annotations

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from cloudet.data.record_validation import validate_record_payload
from cloudet.data.records import RecordFormat, read_record, write_record


def _as_body(doc):
    body = {k: v for k, v in doc.items() if k not in ("version", "units")}
    if "units" in doc and doc["units"] != "mm":
        body["legacy_units"] = doc["units"]
    return body


_COORDINATES = {"xyz": "xyz_mm", "face_xyz": "face_xyz_mm", "xyz_detect": "detect_xyz_mm",
                "covariance": "covariance_mm2", "normal": "normal_xyz"}


def _named_fields(row, keys, reverse):
    if reverse:
        keys = {v: k for k, v in keys.items()}
    return {keys.get(k, k): v for k, v in row.items()}


def _coordinate_row(row, *, reverse):
    return _named_fields(row, _COORDINATES, reverse)


_PRIMITIVE_FIELDS = {"normal": "normal_xyz", "d": "offset_mm", "point": "point_xyz_mm",
                     "center": "centre_xyz_mm", "xyz": "xyz_mm", "direction": "direction_xyz"}


def _group_geometry(doc, reverse):
    result = _named_fields(doc, {"coarse_plane": "coarse_plane_normal_xyz_offset_mm", "clicked": "picked_xyz_mm"},
                           reverse)
    if isinstance(result.get("fit"), dict):
        result["fit"] = {key: [_named_fields(row, _PRIMITIVE_FIELDS, reverse) if isinstance(row, dict) else row
                               for row in entries]
                         if key in ("planes", "circles") and isinstance(entries, list) else entries
                         for key, entries in result["fit"].items()}
    return result


def _geometry_coordinates(doc, reverse):
    result = dict(doc)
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
    "cloudet.geometry": "survey_xyz_and_aligned_xyz_in_aligned_section",
    "cloudet.geometry_summary": "xyz_in_the_frame_named_by_frame",
    "cloudet.overlap_index": "scan_export_xyz",
    "cloudet.photogrammetry_matches": "photogrammetry_xyz_and_registration_xyz",
    "cloudet.photogrammetry": "photogrammetry_xyz",
    "cloudet.reference_points": "observation_scan_export_xyz_or_reference_world_xyz",
    "cloudet.transforms": "row_major_4x4_column_vectors_scan_export_xyz_mm_to_registration_xyz_mm",
}


def _coordinates(doc, name, *, reverse=False):
    result = dict(doc)
    if name == "cloudet.named_faces":
        rows = result.get("faces")
        if reverse and isinstance(rows, list):
            result["faces"] = {row["label"]: row["members"] for row in rows}
            settings = {row["label"]: row["settings"] for row in rows if row.get("settings")}
            if settings:
                result["settings"] = settings
            result["face_ids"] = {row["label"]: row["id"] for row in rows}
        if not reverse and isinstance(rows, dict):
            ids = result.pop("face_ids", {})
            settings = result.pop("settings", {})
            result["faces"] = [
                {"id": ids.get(label) or uuid5(NAMESPACE_URL, f"cloudet:named-face:{label}").hex,
                 "label": label, "members": members, "settings": settings.get(label, {})}
                for label, members in rows.items()
            ]
    if name == "cloudet.mark_group":
        result = _group_geometry(result, reverse)
    elif name in ("cloudet.geometry", "cloudet.geometry_summary"):
        result = _geometry_coordinates(result, reverse)
    if reverse:
        result.pop("coordinate_convention", None)
    elif name in _AXES:
        result.setdefault("coordinate_convention", _AXES[name])
    if name in ("cloudet.markers", "cloudet.photogrammetry"):
        key = "observations" if name == "cloudet.markers" else "points"
        if isinstance(result.get(key), list):
            result[key] = [_coordinate_row(row, reverse=reverse) if isinstance(row, dict) else row for row in result[key]]
    elif name == "cloudet.reference_points" and isinstance(result.get("points"), list):
        points = []
        for point in result["points"]:
            row = dict(point)
            if isinstance(row.get("world"), dict):
                row["world"] = _coordinate_row(row["world"], reverse=reverse)
            if isinstance(row.get("observations"), list):
                row["observations"] = [_coordinate_row(o, reverse=reverse) for o in row["observations"]]
            points.append(row)
        result["points"] = points
    return result


def _schema(name, version, versions=None, *, body=_as_body):
    name = f"cloudet.{name}"

    def convert(doc):
        return _coordinates(body(doc), name)

    return RecordFormat(name, version, {v: convert for v in (versions or (version,))}, 1)


def _recipe_body(doc):
    return {**_as_body(doc), "recipe_version": doc.get("version", 2)}


SETTINGS = _schema("settings", 1)
MANIFEST = _schema("scan_manifest", 1)
SCANS = _schema("scans", 1)
GROUP = _schema("mark_group", 2, (1, 2))
MARKERS = _schema("markers", 3, (1, 2, 3),
                  body=lambda doc: {**_as_body(doc), "observation_version": doc.get("version", 1)})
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
FACES = _schema("named_faces", 2, (1, 2))
RECIPE = _schema("recipe", 3, (1, 2, 3), body=_recipe_body)
GEOMETRY = _schema("geometry", 2, (1, 2))
GEOMETRY_SUMMARY = _schema("geometry_summary", 1)
EXPORT_PENDING = _schema("sticker_export_pending", 1)
PRESENCE = _schema("project_presence", 1)
COMPLETE = _schema("registration_previous", 1)

# These codecs are used at the boundary. Computations still receive their domain
# data, with the same counters, names and orientation conventions as before.
_UNITLESS = {EXCLUSIONS.name, CHECK.name, SOLUTION.name, SOLUTION_NAMES.name,
             FACES.name, COMPLETE.name, PRESENCE.name, EXPORT_PENDING.name}


def validate_payload(path: Path, kind: RecordFormat, contents: dict, *, units: str = "mm", version: int | None = None) -> dict:
    """Decode and validate canonical values before use or publication."""
    body = dict(contents)
    version = kind.version if version is None else version
    if kind is RECIPE:
        version = body.pop("recipe_version", version)
    elif kind is MARKERS:
        version = body.pop("observation_version", version)
    if kind not in (COMPLETE, EXPORT_PENDING, PRESENCE, GEOMETRY_SUMMARY):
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
    return validate_payload(path, kind, document["body"], units=document["units"], version=document["version"])


def store_payload(path: Path, kind: RecordFormat, doc: dict, *, root=None, inputs=(), attachments=None,
                  backup_previous=False) -> Path:
    """Validate a payload and publish its record under the project writer lock."""
    original_version = doc.get("version", kind.version)
    convert = kind.legacy.get(original_version)
    if convert is None:
        raise ValueError(f"{kind.name}: unsupported payload version {original_version!r}")
    body = convert(doc)
    validate_payload(path, kind, body)
    return write_record(path, kind, body, root=root, inputs=inputs, attachments=attachments,
                        backup_previous=backup_previous)


def cache_document(name: str, version: int, data: dict) -> dict:
    """A compact header for regenerable data and its inputs."""
    source = {key: data[key] for key in ("content_sha1", "size_bytes", "source") if key in data}
    conditions = {key: val for key, val in data.items() if key not in source}
    return {"format": f"cloudet.cache.{name}", "version": version, "source": source, "conditions": conditions}


def load_cache(path: Path, name: str, version: int) -> dict:
    from cloudet.data.files import read_json

    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: invalid cache")
    if "format" not in data:
        return data  # interpreted and checked by the existing fingerprint validator
    if (data["format"] != f"cloudet.cache.{name}" or data.get("version") != version
            or not all(isinstance(data.get(key), dict) for key in ("source", "conditions"))):
        raise ValueError(f"{path.name}: cache version is unsupported")
    return {**data["source"], **data["conditions"]}
