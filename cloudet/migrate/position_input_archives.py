"""Keep each earlier input version with the equivalent position-ID record."""

from cloudet.data.calculation_values import VALUE_VERSION, calculation_input_version, calculation_payload_version
from cloudet.data.device_positions import position_record_format, position_record_paths
from cloudet.data.files import content_digest, json_file_bytes, read_bytes, write_json_atomic
from cloudet.data.formats import MARKERS, SCANS, encode_payload, validate_payload
from cloudet.data.input_versions import record_input_fingerprint
from cloudet.data.markers import markers_doc, markers_from_payload
from cloudet.data.record_backups import backup_contents, backup_input, converted_backup_path, position_backup_path
from cloudet.data.records import read_record, record_backup_paths, record_document, record_input, validate_record_document
from cloudet.data.references import reference_points_payload, references_from_payload
from cloudet.migrate.record_conversion import ConversionPreview, decode_conversion_record


_POSITION_VERSIONS_ROLE = "position_input_versions"


def same_converted_position_input(root, relative, data, expected, *, acquisition=False, preview=None):
    """Confirm a prior position input from its archived values before adopting its new version."""
    if data is None or not isinstance(expected, str):
        return False
    path = root / relative
    kind = position_record_format(root, path)
    if kind is None:
        return False
    backup = position_backup_path(path)
    planned = None if preview is None else preview.get(converted_backup_path(backup))
    if planned is None:
        try:
            original = read_bytes(backup)
        except FileNotFoundError:
            return False
        archived = backup_contents(backup, kind, original=original)
    else:
        original, archived = planned.original, planned.converted
    if archived == original:
        return False
    document = validate_record_document(kind, archived, backup)
    entry = next((row for row in document["inputs"] if row["role"] == _POSITION_VERSIONS_ROLE), None)
    if entry is None or not _recorded_version(entry, expected, acquisition=acquisition):
        return False
    return (calculation_input_version(root, relative, data, acquisition=acquisition)
            == calculation_input_version(root, relative, archived, acquisition=acquisition))


def _recorded_version(entry, expected, *, acquisition):
    if expected.startswith(VALUE_VERSION):
        key = "acquisition_version" if acquisition else "observation_version"
        return entry.get(key) == expected
    return expected in entry.get("file_versions", ())


def archive_position_input(root, path, *, document=None):
    """Record earlier values that identify the current linked observations or scans."""
    backup = position_backup_path(path)
    original = read_bytes(backup)
    current = read_record(path, position_record_format(root, path)) if document is None else document
    target = converted_backup_path(backup)
    if target.resolve() != target:
        raise ValueError(f"{target.name}: the converted record points outside its record folder")
    write_json_atomic(target, _position_archive(root, path, current, original), sync=True)


def preview_position_archive(root, path, document, original, preview):
    """Supply the exact input evidence a position link conversion would archive."""
    prior = preview.get(path)
    extra = () if prior is None else (prior.original,)
    record = _position_archive(root, path, document, original, extra=extra)
    target = converted_backup_path(position_backup_path(path))
    preview[target] = ConversionPreview(original, json_file_bytes(record))


def _position_archive(root, path, document, original, *, extra=()):
    backup = position_backup_path(path)
    relative = path.relative_to(root).as_posix()
    kind = position_record_format(root, path)
    before = _position_payload(backup, kind, original)
    versions = _prior_file_versions(path, kind, before, original, extra=extra)
    entry = {**record_input(_POSITION_VERSIONS_ROLE, backup.name, original),
             "file_versions": sorted(versions), "observation_version": calculation_payload_version(relative, before)}
    if kind is MARKERS:
        entry["acquisition_version"] = calculation_payload_version(relative, before, measurement=True, acquisition=True)
    return {**document, "inputs": [backup_input(backup, original), entry]}


def complete_position_archives(root, scans, converted, *, dry_run, preview=None):
    """Prepare comparison records for positions converted before their versions were kept."""
    if scans is None:
        return
    aliases = {entry.legacy_name: entry.id for entry in scans.positions if entry.legacy_name}
    for path in position_record_paths(root):
        backup = position_backup_path(path)
        target = converted_backup_path(backup)
        if path in converted or not path.is_file() or not backup.is_file():
            continue
        kind = position_record_format(root, path)
        original = read_bytes(backup)
        if backup_contents(backup, kind, original=original) != original:
            continue
        values = _position_payload(backup, kind, original)
        planned = None if preview is None else preview.get(path)
        current = read_record(path, kind, contents=None if planned is None else planned.converted)
        linked = _link_archived_values(path, kind, values, current, aliases)
        if linked is None:
            continue
        body = encode_payload(kind, linked)
        validate_payload(path, kind, body)
        document = record_document(kind, body, created=current["created"])
        if dry_run and preview is not None:
            preview_position_archive(root, path, document, original, preview)
        elif not dry_run:
            archive_position_input(root, path, document=document)
        yield target


def _link_archived_values(path, kind, values, current, aliases):
    if kind is MARKERS and values["version"] != MARKERS.version:
        return None
    if kind is SCANS:
        rows = values.get("scans", ())
    elif kind is MARKERS:
        rows = values.get("observations", ())
    else:
        rows = [row for point in values.get("points", ()) for row in point.get("observations", ())]
    names = {row["position"] for row in rows if row.get("position") and not row.get("position_id")}
    if names - aliases.keys():
        return None
    for row in rows:
        name = row.pop("position", "")
        if name and not row.get("position_id"):
            row["position_id"] = aliases[name]
    if kind is SCANS:
        values["positions"] = current["body"].get("positions", [])
        return values
    if kind is MARKERS:
        return markers_doc(markers_from_payload(path, values))
    return reference_points_payload(references_from_payload(values))


def _prior_file_versions(path, kind, before, raw, *, extra):
    matching = {content_digest(raw), record_input_fingerprint(raw, path.stem)}
    prior = {candidate: read_bytes(candidate) for candidate in record_backup_paths(path) if candidate.is_file()}
    for candidate, contents in (*prior.items(), *((path, original) for original in extra)):
        if contents == raw:
            continue
        try:
            values = _position_payload(candidate, kind, contents)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if values == before:
            matching.update((content_digest(contents), record_input_fingerprint(contents, path.stem)))
    return matching


def _position_payload(path, kind, contents):
    document, _ = decode_conversion_record(kind, contents, path)
    return validate_payload(path, kind, document["body"], units=document["units"], version=document["version"])
