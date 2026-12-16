"""Move verified observation versions into the records of saved adjustments."""

from cloudet.data.calculation_values import (
    VALUE_VERSION, calculation_input_version, matching_pair_values, matching_pair_version, solved_matching_frame,
)
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.formats import EDGES, MATCHES, PHOTOGRAMMETRY, TRANSFORMS, load_payload
from cloudet.data.input_versions import INPUTS, is_observation_input, record_input_fingerprint
from cloudet.data.record_backups import archived_input_contents
from cloudet.data.records import read_record, record_backup_paths
from cloudet.data.registration_files import edges_dir, transforms_path
from cloudet.migrate.overlap_generations import verified_overlap_origins
from cloudet.migrate.position_input_archives import same_converted_position_input
from cloudet.migrate.record_conversion import load_conversion_payload


def migrate_observation_document(root, document, kind, *, preview=None):
    """Replace recorded observation versions only when their inputs are still provable."""
    body = document["body"]
    versions = body.get("observation_versions")
    if versions is None and kind is TRANSFORMS:
        versions = {entry["path"]: entry["digest"] if entry.get("present", True) else None
                    for entry in document["inputs"] if is_observation_input(entry["path"])}
    if not versions:
        return None

    updated = dict(versions)
    for relative, expected in versions.items():
        if expected is None:
            continue
        matched = verified_observation_version(root, relative, expected, preview=preview)
        updated[relative] = matched if matched is not None else unverified_observation_version(expected)
    if updated == body.get("observation_versions"):
        return None
    return {**document, "body": {**body, "observation_versions": updated}}


def unverified_observation_version(expected):
    """Keep a recorded fingerprint without claiming to have verified its current file."""
    if isinstance(expected, str) and expected.startswith(VALUE_VERSION):
        return expected
    return VALUE_VERSION + expected if isinstance(expected, str) else "unverified"


def verified_observation_version(root, relative, expected, *, preview=None):
    """Return a current value version only if it represents the recorded observation."""
    path = root / relative
    try:
        planned = None if preview is None else preview.get(path.resolve())
        current = read_bytes(path) if planned is None else planned.converted
        version = calculation_input_version(root, relative, current)
        if expected in (version, content_digest(current)):
            return version
        if planned is not None and expected == content_digest(planned.original):
            return version
        kind = next((key for key in ("scans", "photo_objects", "settings") if INPUTS[key] == relative), "")
        if kind and expected == record_input_fingerprint(current, kind):
            return version
        if path == edges_dir(root) / "index.json" and _same_overlap_index(path, current, expected):
            return version
        if same_converted_position_input(root, relative, current, expected, preview=preview):
            return version
        if _converted_photo_matches(root, relative, current, version, expected):
            return version
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _converted_photo_matches(root, relative, current, version, expected):
    photo_kind = {INPUTS["photogrammetry"]: PHOTOGRAMMETRY, INPUTS["photogrammetry_matches"]: MATCHES}.get(relative)
    if photo_kind is None:
        return False
    backups = record_backup_paths(root / relative)
    if photo_kind is MATCHES:
        backups = backups[1:]
    archived = archived_input_contents(backups, photo_kind, expected)
    if archived is None:
        return False
    if calculation_input_version(root, relative, archived) == version:
        return True
    if photo_kind is not MATCHES:
        return False
    path = root / relative
    pairs = matching_pair_values(load_payload(path, MATCHES, contents=current))
    original = matching_pair_values(load_payload(path, MATCHES, contents=archived))
    registration = transforms_path(root)
    transforms = load_conversion_payload(registration, TRANSFORMS) if registration.is_file() else None
    return solved_matching_frame(transforms, pairs, matching_pair_version(original))


def _same_overlap_index(path, current, expected):
    origins = verified_overlap_origins(read_record(path, EDGES, contents=current))
    if not origins:
        return False
    if expected in origins:
        return True
    current_values = load_conversion_payload(path, EDGES, contents=current)
    for backup in record_backup_paths(path):
        try:
            original = read_bytes(backup)
        except FileNotFoundError:
            continue
        if content_digest(original) == expected:
            prior_values = load_conversion_payload(backup, EDGES, contents=original)
            return {**prior_values, "generation": current_values["generation"]} == current_values
    return False


def converted_overlap_sources(path, current):
    """Yield original index bytes still proven to describe the converted pairs."""
    for backup in record_backup_paths(path):
        try:
            original = read_bytes(backup)
        except FileNotFoundError:
            continue
        if _same_overlap_index(path, current, content_digest(original)):
            yield original
