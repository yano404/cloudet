"""Project records as the values Register and Measure read for calculations."""

from dataclasses import asdict
from pathlib import Path

from cloudet.data.files import content_digest, json_digest
from cloudet.data.formats import EDGES, MARKERS, MATCHES, OBJECTS, PHOTOGRAMMETRY, REFERENCES, SCANS, SETTINGS, TRANSFORMS
from cloudet.data.formats import load_payload
from cloudet.data.object_face_records import measured_object_values
from cloudet.data.photo_exclusions import photo_objects_from_document
from cloudet.data.record_backups import backup_contents
from cloudet.data.records import record_backup_paths

VALUE_VERSION = "values-v1:"
FITTED_PHOTO_INPUT_VERSION = "fitted_photo_input_version"


def _fields(document, names):
    return {name: document[name] for name in names if name in document}


def _scans(document):
    return [(scan["id"], scan["cloud"], scan.get("enabled", True), scan.get("fixed", False),
             scan.get("position_id") or scan.get("position", "")) for scan in document.get("scans", ())]


def _markers(document, *, measurement=False):
    fields = ("scan", "marker", "xyz", "sigma_mm", "covariance", "position", "position_id", "normal",
              "offset_mm", "face_xyz", "sigma_n_mm", "sigma_t_mm")
    if measurement:
        fields += ("plane_id", "circle_index")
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


def fitted_photo_input_version(photos, names):
    """Identify the observed coordinates and errors for the fitted photo points."""
    if photos is None or not names:
        return None
    points = {point.name: point for point in photos.points}
    if not set(names) <= points.keys():
        return None
    values = {}
    for name in names:
        point = points[name]
        default_sigma = photos.sigma_mm if point.sigma_mm is None and point.covariance is None else None
        values[name] = (point.use, point.xyz, point.sigma_mm, point.covariance, default_sigma)
    return _digest_values(values)


def matching_pair_values(document, *, measurement=False):
    """The correspondences and original point coordinates used as observations."""
    fields = ("photo", "marker") if measurement else ("photo", "marker", "photo_xyz")
    pairs = (row for row in document.get("pairs", ()) if not row.get("excluded"))
    return [_fields(row, fields) for row in sorted(pairs, key=lambda row: row["photo"])]



def registered_matching_frame(root, registration, *, current=None, previous=None):
    """Use the solved frame when a migrated matching still observes exactly its pairs."""
    photo = (registration or {}).get("photogrammetry") or {}
    if not photo.get("similarity") or registration.get("converged") is False:
        return False
    observed = {(point["name"], point["marker"]) for point in photo.get("points", ())
                if "name" in point and "marker" in point}
    if not observed:
        return False
    path = Path(root) / "registration" / "photogrammetry_matches.json"
    if previous is None:
        _, *backups = record_backup_paths(path)
        for backup in backups:
            try:
                previous = backup_contents(backup, MATCHES)
                break
            except FileNotFoundError:
                pass
    if previous is None:
        return False
    try:
        current_pairs = matching_pair_values(load_payload(path, MATCHES, contents=current))
        previous_pairs = matching_pair_values(load_payload(path, MATCHES, contents=previous))
    except (OSError, ValueError):
        return False
    pairs = {(pair["photo"], pair["marker"]) for pair in current_pairs}
    return current_pairs == previous_pairs and pairs == observed


def _matches(document, *, measurement):
    values = {"pairs": matching_pair_values(document, measurement=measurement)}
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


def _objects(document, *, measurement):
    if measurement:
        return measured_object_values(document)
    return sorted((obj.id, sorted(obj.points)) for obj in photo_objects_from_document(document))


def _settings(document, *, acquisition=False):
    from cloudet.data.settings import CloudetSettings

    defaults = CloudetSettings()
    values = {"photogrammetry_sigma_mm": document.get("registration", {}).get(
        "photogrammetry_sigma_mm", defaults.registration.photogrammetry_sigma_mm)}
    if acquisition:
        names = ("pick_same_face_mm", "pick_angle_mrad", "circle_plane_mm", "circle_plane_deg")
        values["face_acquisition_rules"] = {key: document.get("rules", {}).get(key, getattr(defaults.rules, key))
                                            for key in names}
        values["face_acquisition_detection"] = {**asdict(defaults.detection), **document.get("detection", {})}
    return values


def registration_settings_values(document):
    """Keep the settings that a saved Register solution used to track."""
    return {key: value for key, value in document.items() if key not in ("view", "name_rules", "rules")}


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


def _calculation_record(relative, measurement, acquisition):
    if relative == "registration/photogrammetry_matches.json":
        return MATCHES, lambda document: _matches(document, measurement=measurement)
    if relative == "objects/objects.json":
        return OBJECTS, lambda document: _objects(document, measurement=measurement)
    if acquisition and relative == "registration/markers.json":
        return MARKERS, lambda document: _markers(document, measurement=True)
    if measurement and relative == "settings.json":
        return SETTINGS, lambda document: _settings(document, acquisition=acquisition)
    if relative == "settings.json":
        return SETTINGS, registration_settings_values
    if measurement and _is_pose(relative):
        return TRANSFORMS, _pose
    return _PROJECTED.get(relative)


def calculation_input_version(root, relative, data, *, measurement=False, byte_digest=None,
                              acquisition=False):
    """Hash the values used by an operation, retaining bytes for opaque input files."""
    if data is None:
        if measurement and relative == "settings.json":
            return _digest_values(_settings({}, acquisition=acquisition))
        return None
    record = _calculation_record(relative, measurement, acquisition)
    if record is None:
        return VALUE_VERSION + (byte_digest or content_digest(data))
    kind, projection = record
    path = Path(root) / relative
    document = load_payload(path, kind, contents=data)
    return _projected_input_version(relative, document, projection)


def calculation_payload_version(relative, document, *, measurement=False, acquisition=False):
    """Fingerprint decoded observation values, including values supplied during explicit conversion."""
    _, projection = _calculation_record(relative, measurement, acquisition)
    return _projected_input_version(relative, document, projection)


def _projected_input_version(relative, document, projection):
    try:
        values = projection(document)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{relative}: invalid calculation input") from error
    return _digest_values(values)


def _digest_values(values):
    return VALUE_VERSION + json_digest(values, separators=(",", ":"), ensure_ascii=False)
