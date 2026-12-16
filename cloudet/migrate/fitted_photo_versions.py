"""Recover the fitted photo observations an earlier adjustment actually used."""

from cloudet.data.calculation_values import (
    FITTED_PHOTO_INPUT_VERSION, VALUE_VERSION, calculation_input_version, fitted_photo_input_version,
)
from cloudet.data.files import content_digest, json_file_bytes, read_bytes
from cloudet.data.formats import PHOTOGRAMMETRY, SOLUTION, TRANSFORMS, validate_payload
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_path
from cloudet.data.record_backups import backup_contents
from cloudet.data.records import record_backup_paths
from cloudet.data.registration_files import registration_dir, registration_identity
from cloudet.data.solution_catalogue import saved_solution_identity
from cloudet.data.solutions import solution_from_payload
from cloudet.migrate.observation_versions import migrate_observation_document
from cloudet.migrate.record_conversion import decode_conversion_record
from cloudet.migrate.record_locations import project_records


def migrate_adjustment_document(root, path, document, *, preview=None):
    """Convert the adjustment's observation evidence, including the fitted photo points."""
    observed = migrate_observation_document(root, document, TRANSFORMS, preview=preview)
    updated = observed if observed is not None else document
    body = updated["body"]
    if FITTED_PHOTO_INPUT_VERSION in body:
        return observed
    points = (body.get("photogrammetry") or {}).get("points", ())
    names = tuple(point["name"] for point in points)
    if not names:
        return observed
    photo_path = photogrammetry_path(root)
    relative = photo_path.relative_to(root).as_posix()
    expected = _recorded_photo_version(root, path, updated, relative)
    if expected is None:
        return observed
    for original, current in _photo_sources(photo_path, preview):
        try:
            version = calculation_input_version(root, relative, current)
            digest = content_digest(original)
            if expected in (version, digest, VALUE_VERSION + digest):
                fitted = fitted_photo_input_version(load_photogrammetry(root, contents=current), names)
                if fitted is not None:
                    return {**updated, "body": {**body, FITTED_PHOTO_INPUT_VERSION: fitted}}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return observed


def _recorded_photo_version(root, path, document, relative):
    body = document["body"]
    versions = body.get("observation_versions") or {}
    if relative in versions:
        return versions[relative]
    for entry in document["inputs"]:
        if entry["path"] == relative and entry.get("present", True):
            return entry["digest"]
    try:
        entry = _matching_solution(root, path, body)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if entry is None:
        return None
    observations = entry.extra.get("observation_versions") or {}
    if relative in observations:
        return observations[relative]
    recorded = entry.inputs.get("photogrammetry", {})
    return recorded.get("sha256") if recorded.get("path") == relative else None


def _matching_solution(root, path, body):
    identity = body.get("adjustment_id")
    if not identity:
        original = read_bytes(path)
        document, version = decode_conversion_record(TRANSFORMS, original, path)
        contents = json_file_bytes(document) if version is not None else original
        identity = registration_identity(root, body, contents=contents)
    preferred = path.stem.removeprefix("transforms").removeprefix("_") if path.parent == registration_dir(root) else None
    entries = (_solution_for_photo_conversion(source) for source, kind in project_records(root) if kind is SOLUTION)
    matching = [entry for entry in entries if saved_solution_identity(root, entry) == identity]
    return min(matching, key=lambda entry: (entry.id != preferred, entry.created), default=None)


def _solution_for_photo_conversion(path):
    document, _ = decode_conversion_record(SOLUTION, read_bytes(path), path)
    payload = validate_payload(path, SOLUTION, document["body"], units=document["units"], version=document["version"])
    return solution_from_payload(path, payload)


def _photo_sources(path, preview):
    planned = None if preview is None else preview.get(path.resolve())
    if planned is not None:
        yield planned.original, planned.converted
    else:
        try:
            current = read_bytes(path)
        except FileNotFoundError:
            pass
        else:
            yield current, current
    for backup in record_backup_paths(path):
        try:
            original = read_bytes(backup)
            yield original, backup_contents(backup, PHOTOGRAMMETRY, original=original)
        except (OSError, ValueError):
            continue
