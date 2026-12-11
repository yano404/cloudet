"""Project records as the values Register and Measure read for calculations."""

from pathlib import Path

from cloudet.data.files import content_digest, json_digest
from cloudet.data.formats import EDGES, MARKERS, MATCHES, OBJECTS, PHOTOGRAMMETRY, REFERENCES, SCANS, SETTINGS, TRANSFORMS
from cloudet.data.formats import load_payload
from cloudet.data.photo_exclusions import photo_objects_from_document

VALUE_VERSION = "values-v1:"


def _fields(document, names):
    return {name: document[name] for name in names if name in document}


def _scans(document):
    return [(scan["id"], scan["cloud"], scan.get("enabled", True), scan.get("fixed", False),
             scan.get("position_id") or scan.get("position", "")) for scan in document.get("scans", ())]


def _markers(document):
    fields = ("scan", "marker", "xyz", "sigma_mm", "covariance", "position", "position_id", "normal",
              "offset_mm", "face_xyz", "sigma_n_mm", "sigma_t_mm")
    observations = [
        {**_fields(row, fields), "class": row.get("class", "cone"), "use": row.get("use", True)}
        for row in document.get("observations", ())
    ]
    observations.sort(key=lambda row: (row["scan"], row["marker"], row["class"], row.get("position_id", "")))
    return {"sigma_mm": document.get("sigma_mm"), "observations": observations}


def _photo(document):
    return {
        "units": document.get("units", "mm"),
        "sigma_mm": document.get("sigma_mm"),
        "points": [
            {**_fields(row, ("name", "xyz", "sigma_mm", "covariance")), "use": row.get("use", True)}
            for row in document.get("points", ())
        ],
    }


def _matches(document, *, measurement):
    fields = ("photo", "marker") if measurement else ("photo", "marker", "photo_xyz")
    pairs = sorted((row for row in document.get("pairs", ()) if not row.get("excluded")), key=lambda row: row["photo"])
    values = {"pairs": [_fields(row, fields) for row in pairs]}
    if not measurement:
        values["similarity"] = document["similarity"]
    return values


def _references(document):
    fields = ("scan", "xyz", "covariance", "kind", "position", "position_id")
    return [
        {
            **_fields(point, ("name", "world")),
            "observations": [
                {**_fields(row, fields), "use": row.get("use", True)} for row in point.get("observations", ())
            ],
        }
        for point in document.get("points", ())
    ]


def _overlap_index(document):
    return {
        **_fields(document, ("params", "centers")),
        "pairs": [_fields(pair, ("source", "target", "status", "overlap_points")) for pair in document.get("pairs", ())],
    }


def _face_values(face):
    return _fields(face, ("id", "name", "direction", "photo", "excluded_photo", "sources", "assumed_error_mm"))


def _objects(document, *, measurement):
    if not measurement:
        return sorted((obj.id, sorted(obj.points)) for obj in photo_objects_from_document(document))
    return {
        "objects": [{**_fields(obj, ("id", "name")), "faces": [_face_values(face) for face in obj.get("faces", ())]}
                    for obj in document.get("objects", ())],
        "unassigned": [_face_values(face) for face in document.get("unassigned", ())],
    }


def _settings(document):
    from cloudet.data.settings import RegistrationParams

    return {"photogrammetry_sigma_mm": document.get("registration", {}).get(
        "photogrammetry_sigma_mm", RegistrationParams().photogrammetry_sigma_mm)}


def _is_pose(relative):
    return relative.startswith("registration/transforms") and relative.endswith(".json")


def _pose(document):
    return _fields(document, ("adjustment_id", "coordinate_convention", "reference", "converged", "transforms",
                              "photogrammetry"))


_PROJECTED = {
    "scans.json": (SCANS, _scans),
    "registration/markers.json": (MARKERS, _markers),
    "registration/photogrammetry.json": (PHOTOGRAMMETRY, _photo),
    "objects/references.json": (REFERENCES, _references),
    "registration/edges/index.json": (EDGES, _overlap_index),
}


def _calculation_record(relative, measurement):
    if relative == "registration/photogrammetry_matches.json":
        return MATCHES, lambda document: _matches(document, measurement=measurement)
    if relative == "objects/objects.json":
        return OBJECTS, lambda document: _objects(document, measurement=measurement)
    if measurement and relative == "settings.json":
        return SETTINGS, _settings
    if measurement and _is_pose(relative):
        return TRANSFORMS, _pose
    return _PROJECTED.get(relative)


def calculation_input_version(root, relative, data, *, measurement=False, byte_digest=None):
    """Hash the values used by an operation, retaining bytes for opaque input files."""
    if data is None:
        if measurement and relative == "settings.json":
            return _digest_values(_settings({}))
        return None
    record = _calculation_record(relative, measurement)
    if record is None:
        return VALUE_VERSION + (byte_digest or content_digest(data))
    kind, projection = record
    path = Path(root) / relative
    document = load_payload(path, kind, contents=data)
    try:
        values = projection(document)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{relative}: invalid calculation input") from error
    return _digest_values(values)


def _digest_values(values):
    return VALUE_VERSION + json_digest(values, separators=(",", ":"), ensure_ascii=False)
