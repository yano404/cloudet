"""Prepare saved inputs for comparison without altering the restoration copies."""

from cloudet.data.calculation_values import matching_pair_values, matching_pair_version
from cloudet.data.files import read_bytes, write_json_atomic
from cloudet.data.formats import MATCHES, OBJECTS, PHOTOGRAMMETRY, RECIPE, REFERENCES, SETTINGS, encode_payload, validate_payload
from cloudet.data.record_backups import backup_input, converted_backup_path
from cloudet.data.records import record_backup_paths, validate_record_document
from cloudet.migrate.record_conversion import decode_conversion_record, load_conversion_payload
from cloudet.data.schema import recipe_needs_conversion
from cloudet.migrate.recipe_records import migrate_recipe
from cloudet.migrate.settings_records import migrate_settings


def migrate_matching(path, payload, *, source_version):
    """Retain the original correspondences used to recognize the same solved frame."""
    if payload.get("original_pair_version") is not None:
        return None
    originals = record_backup_paths(path)[1:]
    if originals:
        original = load_conversion_payload(originals[0], MATCHES)
    elif source_version is not None:
        original = payload
    else:
        return None
    pairs = matching_pair_values(original)
    return {**payload, "original_pair_version": matching_pair_version(pairs)} if pairs else None


def convert_input_backups(path, kind, contents, pending, *, dry_run):
    """Yield the current-format archives needed for comparison with saved inputs."""
    if kind not in (MATCHES, OBJECTS, PHOTOGRAMMETRY, RECIPE, REFERENCES, SETTINGS):
        return
    backups = record_backup_paths(path)
    if pending is not None and pending not in backups:
        backups = (*backups, pending)
    for backup in backups:
        if backup == pending:
            original, source = contents, path
        elif backup.is_file():
            original, source = read_bytes(backup), backup
        else:
            continue
        document, previous = decode_conversion_record(kind, original, source)
        payload = validate_payload(path, kind, document["body"], units=document["units"], version=document["version"])
        updated = _archive_values(path, kind, payload)
        if updated is not None:
            document = {**document, "body": encode_payload(kind, updated)}
        if previous is None and updated is None:
            continue
        target = converted_backup_path(backup)
        if backup.is_symlink() or target.resolve() != target:
            raise ValueError(f"{backup.name}: an archived input points outside its record folder")
        input_entry = backup_input(backup, original)
        if _matches_original(target, kind, input_entry):
            continue
        validate_payload(path, kind, document["body"], units=document["units"], version=document["version"])
        if not dry_run:
            target.parent.mkdir(exist_ok=True)
            write_json_atomic(target, {**document, "inputs": [input_entry]}, sync=True)
        yield target


def _archive_values(path, kind, payload):
    if kind is SETTINGS:
        return migrate_settings(path.parent, payload)
    if kind is RECIPE and recipe_needs_conversion(payload):
        return migrate_recipe(payload)
    return None


def _matches_original(path, kind, input_entry):
    try:
        document = validate_record_document(kind, read_bytes(path), path)
    except FileNotFoundError:
        return False
    return input_entry in document["inputs"]
