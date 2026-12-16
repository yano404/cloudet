"""Carry verified inputs forward when converting a saved measurement."""

from itertools import chain

from cloudet.data.calculation_values import VALUE_VERSION
from cloudet.data.exports import EXPORT_CONVERSION_SOURCE, export_record, export_record_format
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.formats import MARK_PLANE, OBJECTS, RECIPE, SETTINGS, load_payload
from cloudet.data.input_versions import INPUTS, measurement_input_version
from cloudet.data.mark_planes.paths import PLANE_CONVERSION_ORIGIN, is_saved_plane_record
from cloudet.data.record_backups import archived_input_contents, converted_input_pairs
from cloudet.data.records import UnsupportedRecord, original_record_digest, record_backup_paths
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT
from cloudet.migrate.position_input_archives import same_converted_position_input


def migrate_measurement_document(root, document, *, preview=None):
    """Replace input identities proved to represent the same measurement values."""
    inputs = [_migrate_input(root, entry, preview) for entry in document["inputs"]]
    return {**document, "inputs": inputs} if inputs != document["inputs"] else None


def _migrate_input(root, entry, preview):
    relative = entry["path"]
    path = root / relative
    recorded_values = entry.get("values")
    was_present = entry.get("present", True)
    unverified = f"unverified:{entry['digest']}"
    try:
        planned = None if preview is None else preview.get(path.resolve())
        try:
            data = read_bytes(path) if planned is None else planned.converted
        except FileNotFoundError:
            data = None
        current = measurement_input_version(root, entry, data)
        if current is not None and current != recorded_values:
            if not was_present and recorded_values is None:
                equivalent = current == measurement_input_version(root, entry, None)
            else:
                evidence = recorded_values if isinstance(recorded_values, str) and recorded_values != unverified else None
                equivalent = data is not None and _same_measurement_input(root, entry, data, current,
                                                                           evidence=evidence, preview=preview)
            if equivalent:
                return {**entry, "values": current}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {**entry, "values": unverified} if was_present and not isinstance(recorded_values, str) else entry


def _same_measurement_input(root, entry, data, current, *, evidence, preview):
    relative = entry["path"]
    path = root / relative
    raw = entry["digest"]
    expected = evidence if evidence is not None else raw
    if evidence is None and content_digest(data) == raw:
        return True
    if same_converted_position_input(root, relative, data, expected,
                                     acquisition=entry.get("face_acquisition") is True, preview=preview):
        return True
    planned = None if preview is None else preview.get(path.resolve())
    if relative == INPUTS["settings"]:
        return any(content_digest(before) == raw and measurement_input_version(root, entry, converted) == current
                   for before, converted in _possible_input_pairs(path, SETTINGS, planned))
    if relative == INPUTS["photo_objects"]:
        if content_digest(data) == raw:
            return True
        previous = (planned.converted if planned is not None and content_digest(planned.original) == raw else
                    archived_input_contents(record_backup_paths(path), OBJECTS, raw))
        return previous is not None and measurement_input_version(root, entry, previous) == current
    return _same_geometry_input(path, data, expected, planned)


def _possible_input_pairs(path, kind, planned):
    prior = () if planned is None else ((planned.original, planned.converted),)
    return chain(prior, converted_input_pairs(path, kind))


def _same_geometry_input(path, data, expected, planned):
    if path.suffix != ".json":
        return False
    if is_saved_plane_record(path):
        original = original_record_digest(path, MARK_PLANE, data, PLANE_CONVERSION_ORIGIN)
        return original is not None and expected in (original, VALUE_VERSION + original)
    if export_record(path, FACE_RECIPE_EXPORT, data) is not None:
        original = original_record_digest(path, export_record_format(FACE_RECIPE_EXPORT), data, EXPORT_CONVERSION_SOURCE)
        return original is not None and expected in (original, VALUE_VERSION + original)
    try:
        current = load_payload(path, RECIPE, contents=data)
    except UnsupportedRecord:
        return False
    for original, converted in _possible_input_pairs(path, RECIPE, planned):
        digest = content_digest(original)
        if expected in (digest, VALUE_VERSION + digest):
            return current == load_payload(path, RECIPE, contents=converted)
    return False
