"""Move verified observation versions into the records of saved adjustments."""

from pathlib import Path

from cloudet.data.calculation_values import VALUE_VERSION, calculation_input_version
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.formats import EDGES, SOLUTION, TRANSFORMS
from cloudet.data.input_versions import is_observation_input, observation_version_changes
from cloudet.data.overlap_files import OVERLAP_CONVERSION_SOURCE
from cloudet.data.project_updates import project_update
from cloudet.data.records import original_record_digest, record_backup_paths
from cloudet.data.registration_files import edges_dir
from cloudet.migrate.record_conversion import decode_conversion_record, load_conversion_payload, publish_conversion
from cloudet.migrate.record_locations import project_records


def migrate_observation_versions(root: Path, *, dry_run: bool) -> tuple[Path, ...]:
    """Retain all verified observation versions together with the saved results."""
    changes = []
    for path, kind in project_records(root):
        if kind not in (TRANSFORMS, SOLUTION):
            continue
        if path.resolve() != path:
            raise ValueError(f"{path.name}: the saved solution points outside its record location")
        document, version = decode_conversion_record(kind, read_bytes(path), path)
        updated = migrate_observation_document(root, document, kind)
        if updated is not None:
            changes.append((path, kind, updated, version))
    targets = tuple(path for path, _, _, _ in changes)
    if not dry_run and targets:
        with project_update(root, targets):
            for path, kind, document, version in changes:
                publish_conversion(path, kind, document, version)
    return targets


def migrate_observation_document(root, document, kind):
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
        matched = _verified_value_version(root, relative, expected)
        if matched is not None:
            updated[relative] = matched
        elif not expected.startswith(VALUE_VERSION) and "observation_versions" not in body:
            return None
    if updated == body.get("observation_versions"):
        return None
    return {**document, "body": {**body, "observation_versions": updated}}


def _verified_value_version(root, relative, expected):
    path = root / relative
    try:
        current = read_bytes(path)
        version = calculation_input_version(root, relative, current)
        if expected in (version, content_digest(current)):
            return version
        if path == edges_dir(root) / "index.json" and _same_overlap_index(path, current, expected):
            return version
        if not observation_version_changes(root, {relative: expected}):
            return version
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _same_overlap_index(path, current, expected):
    origin = original_record_digest(path, EDGES, current, OVERLAP_CONVERSION_SOURCE)
    if origin is None:
        return False
    if origin == expected:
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
