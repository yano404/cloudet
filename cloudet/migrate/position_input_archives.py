"""Keep each earlier input version with the equivalent position-ID record."""

from cloudet.data.calculation_values import calculation_payload_version
from cloudet.data.device_positions import POSITION_VERSIONS_ROLE, position_record_format, position_record_paths
from cloudet.data.files import content_digest, read_bytes, write_json_atomic
from cloudet.data.formats import MARKERS, SCANS, encode_payload, validate_payload
from cloudet.data.input_versions import record_input_fingerprint
from cloudet.data.markers import markers_doc, markers_from_payload
from cloudet.data.record_backups import backup_contents, backup_input, converted_backup_path, position_backup_path
from cloudet.data.records import read_record, record_backup_paths, record_document, record_input
from cloudet.data.references import reference_points_payload, references_from_payload
from cloudet.migrate.record_conversion import decode_conversion_record


def archive_position_input(root, path, *, document=None):
    """Record earlier values that identify the current linked observations or scans."""
    backup = position_backup_path(path)
    relative = path.relative_to(root).as_posix()
    kind = position_record_format(root, path)
    raw = read_bytes(backup)
    before = _position_payload(backup, kind, raw)
    versions = _prior_file_versions(path, kind, before, raw)
    entry = {**record_input(POSITION_VERSIONS_ROLE, backup.name, raw),
             "file_versions": sorted(versions), "observation_version": calculation_payload_version(relative, before)}
    if kind is MARKERS:
        entry["acquisition_version"] = calculation_payload_version(relative, before, measurement=True, acquisition=True)
    current = read_record(path, kind) if document is None else document
    target = converted_backup_path(backup)
    if target.resolve() != target:
        raise ValueError(f"{target.name}: the converted record points outside its record folder")
    target.parent.mkdir(exist_ok=True)
    write_json_atomic(target, {**current, "inputs": [backup_input(backup, raw), entry]}, sync=True)


def complete_position_archives(root, scans, converted, *, dry_run):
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
        current = read_record(path, kind)
        linked = _link_archived_values(path, kind, values, current, aliases)
        if linked is None:
            continue
        body = encode_payload(kind, linked)
        validate_payload(path, kind, body)
        if not dry_run:
            archive_position_input(root, path, document=record_document(kind, body, created=current["created"]))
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


def _prior_file_versions(path, kind, before, raw):
    matching = {content_digest(raw), record_input_fingerprint(raw, path.stem)}
    for candidate in record_backup_paths(path):
        if not candidate.is_file():
            continue
        contents = read_bytes(candidate)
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
