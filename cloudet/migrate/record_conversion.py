"""Decode and preserve earlier records during an explicit conversion."""

from dataclasses import replace
from datetime import datetime, timezone

from cloudet.data.files import copy_atomic, read_bytes, write_json_atomic
from cloudet.data.formats import MARKERS, MARK_PLANE, TRANSFORMS, encode_payload, payload_versions, validate_payload
from cloudet.data.mark_planes.paths import PLANE_CONVERSION_ORIGIN
from cloudet.data.record_backups import backup_attachments
from cloudet.data.records import (
    UnsupportedRecord, conversion_origin, format_backup_path, original_record_digest, previous_record_path, record_document, record_json,
    record_timestamp, validate_envelope,
)
from cloudet.data.registration_files import TRANSFORMS_CONVERSION_ORIGIN
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.migrate.survey_results import upgrade_survey_result


def decode_conversion_record(kind, data, path):
    """Return the current envelope and any source version requiring replacement."""
    original = record_json(kind, data, path)
    if "format" in original:
        if kind is MEASURE_RESULTS and original["format"] == kind.name and original.get("version") == 1:
            validate_envelope(replace(kind, version=1), original)
            current = {**original, "version": kind.version, "body": upgrade_survey_result(original["body"])}
            return validate_envelope(kind, current), 1
        return validate_envelope(kind, original), None
    version = original.get("version", 1)
    if type(version) is not int or version not in payload_versions(kind):
        raise UnsupportedRecord(f"{kind.name}: unsupported source version {version!r}")
    body = encode_payload(kind, {**original, "version": version} if kind is MARKERS else original)
    inputs = ()
    if kind is TRANSFORMS and not body.get("adjustment_id"):
        inputs = (conversion_origin(TRANSFORMS_CONVERSION_ORIGIN, path, body, data),)
    return record_document(kind, body, created=_created_time(original, path), inputs=inputs), version


def load_conversion_payload(path, kind):
    """Read values for conversion, leaving the source file untouched."""
    document, _ = decode_conversion_record(kind, read_bytes(path), path)
    return validate_payload(path, kind, document["body"], units=document["units"], version=document["version"])


def publish_conversion(path, kind, document, version, *, attachments=(), backup=None):
    """Keep the original bytes and any referenced files before replacing a record."""
    validate_envelope(kind, document)
    if backup is None:
        backup = previous_record_path(path) if version is None else format_backup_path(path, version)
    if version is not None and backup.exists() and read_bytes(backup) != read_bytes(path):
        raise ValueError(f"{path.name}: migration backup already holds different data")
    if attachments:
        backup_attachments(path, backup, lambda: attachments)
    if version is None or not backup.exists():
        copy_atomic(path, backup)
    if kind is TRANSFORMS and not document["body"].get("adjustment_id"):
        previous = read_bytes(backup)
        origin = conversion_origin(TRANSFORMS_CONVERSION_ORIGIN, path, document["body"], previous)
        if version is None:
            digest = original_record_digest(path, kind, previous, TRANSFORMS_CONVERSION_ORIGIN)
            if digest is not None:
                origin["digest"] = digest
        document = _with_origin(document, origin)
    if kind is MARK_PLANE:
        origin = conversion_origin(PLANE_CONVERSION_ORIGIN, path, document["body"], read_bytes(backup))
        document = _with_origin(document, origin)
    return write_json_atomic(path, document, sync=True)


def _with_origin(document, origin):
    provenance = [entry for entry in document["inputs"] if entry["role"] != origin["role"]]
    return {**document, "inputs": [*provenance, origin]}


def _created_time(document, path):
    recorded = document.get("created") or document.get("created_utc") or document.get("opened_at")
    if isinstance(recorded, str):
        try:
            return record_timestamp(recorded)
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
