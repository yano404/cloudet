"""Decode and preserve earlier records during an explicit conversion."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone

from cloudet.data.exports import EXPORT_CONVERSION_SOURCE, export_record_format
from cloudet.data.files import content_digest, copy_atomic, json_file_bytes, read_bytes, write_json_atomic
from cloudet.data.formats import MARKERS, MARK_PLANE, MATCHES, TRANSFORMS, encode_payload, payload_versions, validate_payload
from cloudet.data.mark_planes.paths import PLANE_CONVERSION_ORIGIN
from cloudet.data.record_backups import backup_attachments
from cloudet.data.records import (
    UnsupportedRecord, conversion_backup_path, conversion_origin, original_record_digest, record_document, record_json,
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


def load_conversion_payload(path, kind, *, contents=None):
    """Read values for conversion, leaving the source file untouched."""
    document, _ = decode_conversion_record(kind, read_bytes(path) if contents is None else contents, path)
    return validate_payload(path, kind, document["body"], units=document["units"], version=document["version"])


def conversion_adjustment_identity(path, *, derive_only=False):
    """Identify an earlier adjustment from its preserved bytes for explicit conversion."""
    original = read_bytes(path)
    document, version = decode_conversion_record(TRANSFORMS, original, path)
    if identity := document["body"].get("adjustment_id"):
        return None if derive_only else identity
    encoded = original if version is None else json_file_bytes(document)
    return original_record_digest(path, TRANSFORMS, encoded, TRANSFORMS_CONVERSION_ORIGIN) or content_digest(encoded)


def publish_conversion(path, kind, document, version, *, attachments=(), backup=None):
    """Keep the original bytes and any referenced files before replacing a record."""
    original = read_bytes(path)
    converted = _converted_document(path, kind, document, version, original)
    if backup is None:
        backup = conversion_backup_path(path, original, version)
    if backup.is_symlink() or (backup.exists() and read_bytes(backup) != original):
        raise ValueError(f"{path.name}: migration backup already holds different data")
    if attachments:
        backup_attachments(path, backup, lambda: attachments)
    if not backup.exists():
        copy_atomic(path, backup)
    # The timestamps tell Register whether matching happened after the adjustment.
    keep_time = kind in (MATCHES, TRANSFORMS)
    return write_json_atomic(path, converted, sync=True, preserve_metadata=keep_time)


@dataclass(frozen=True)
class ConversionPreview:
    """The input bytes before conversion and the bytes that would be published."""

    original: bytes
    converted: bytes


def preview_conversion(path, kind, document, version, original):
    """Prepare the same output as publication, without touching the record or its backup."""
    return ConversionPreview(original, json_file_bytes(_converted_document(path, kind, document, version, original)))


def _converted_document(path, kind, document, version, original):
    validate_envelope(kind, document)
    if kind is TRANSFORMS and not document["body"].get("adjustment_id"):
        origin = conversion_origin(TRANSFORMS_CONVERSION_ORIGIN, path, document["body"], original)
        if version is None:
            digest = original_record_digest(path, kind, original, TRANSFORMS_CONVERSION_ORIGIN)
            if digest is not None:
                origin["digest"] = digest
        document = _with_origin(document, origin)
    if kind is MARK_PLANE:
        origin = conversion_origin(PLANE_CONVERSION_ORIGIN, path, document["body"], original)
        document = _with_origin(document, origin)
    return document


def publish_export_conversion(path, kind, document, updated, original):
    """Keep the export header and its original bytes while converting the payload."""
    if read_bytes(path) != original:
        raise ValueError(f"{path.name}: the export changed during conversion; run it again.")
    return publish_conversion(path, export_record_format(kind), _export_document(path, document, updated, original), None)


def preview_export_conversion(path, kind, document, updated, original):
    """Prepare a converted export with the same input evidence as publication."""
    return preview_conversion(path, export_record_format(kind), _export_document(path, document, updated, original),
                              None, original)


def _export_document(path, document, updated, original):
    origin = conversion_origin(EXPORT_CONVERSION_SOURCE, path, updated, original)
    return _with_origin({**document, "body": updated}, origin)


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
