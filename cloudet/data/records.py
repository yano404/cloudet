"""Versioned project records and their on-save migration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import content_digest, copy_atomic, project_writer, read_bytes, write_atomic, write_json_atomic


class InvalidRecord(CalculationRefused):
    """The saved record does not follow its declared format."""


class UnsupportedRecord(InvalidRecord):
    """The record belongs to a different format or requires a newer reader."""


@dataclass(frozen=True)
class RecordFormat:
    name: str
    version: int
    legacy: Mapping[int, Callable[[dict], dict]] = field(default_factory=dict)
    default_legacy_version: int = 1
    previous_versions: Mapping[int, Callable[[dict], dict]] = field(default_factory=dict)


def record_input(role: str, path: str, data: bytes | None) -> dict:
    """Provenance of a read, including an input that did not exist."""
    version = {"role": role, "path": path, "algorithm": "sha256", "digest": content_digest(data or b"")}
    if data is None:
        version["present"] = False
    return version


def record_inputs(root: str | Path, reads: Mapping[Path, bytes | None]) -> tuple[dict, ...]:
    """Project-relative provenance for the bytes captured during an operation."""
    return tuple(record_input(path.stem, Path(os.path.relpath(path, root)).as_posix(), data)
                 for path, data in sorted(reads.items()))


def edit_timestamp() -> str:
    """Return the current UTC time at the precision used by edit histories."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _timestamp(value: str | None) -> str:
    stamp = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("record creation time must include its UTC offset")
    return stamp.astimezone(timezone.utc).isoformat()


def record_document(kind: RecordFormat, body: dict, *, created: str | None = None, units: str = "mm",
                    inputs: Sequence[dict] = ()) -> dict:
    document = {"format": kind.name, "version": kind.version, "units": units, "created": _timestamp(created),
                "inputs": list(inputs), "body": body}
    return _validate(kind, document)


def _validate(kind: RecordFormat, doc: dict) -> dict:
    if doc.get("format") != kind.name:
        raise UnsupportedRecord(f"expected {kind.name}, found {doc.get('format')!r}")
    version = doc.get("version")
    if type(version) is not int or version != kind.version:
        raise UnsupportedRecord(f"{kind.name}: unsupported version {version!r}")
    if doc.get("units") != "mm":
        raise InvalidRecord(f"{kind.name}: expected units mm")
    try:
        created = doc["created"]
        stamp = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except (AttributeError, KeyError, ValueError) as error:
        raise InvalidRecord(f"{kind.name}: invalid creation time") from error
    if stamp.utcoffset() != timedelta(0):
        raise InvalidRecord(f"{kind.name}: creation time must be in UTC")
    if not isinstance(doc.get("body"), dict) or not isinstance(doc.get("inputs"), list):
        raise InvalidRecord(f"{kind.name}: body must be an object and inputs must be a list")
    for rec in doc["inputs"]:
        fields = ("role", "path", "algorithm", "digest")
        if not isinstance(rec, dict) or any(not isinstance(rec.get(k), str) or not rec[k] for k in fields):
            raise InvalidRecord(f"{kind.name}: invalid input provenance")
        if "present" in rec and type(rec["present"]) is not bool:
            raise InvalidRecord(f"{kind.name}: input presence must be boolean")
        path = rec["path"]
        if PurePosixPath(path).is_absolute() or PureWindowsPath(path).drive or "\\" in path:
            raise InvalidRecord(f"{kind.name}: expected a project-relative input path")
        if (rec["algorithm"] != "sha256" or len(rec["digest"]) != 64
                or any(c not in "0123456789abcdef" for c in rec["digest"])):
            raise InvalidRecord(f"{kind.name}: invalid SHA-256 digest")
    return doc


def record_json(kind: RecordFormat, data: bytes, path: Path) -> dict:
    """Parse a record as a JSON object, reporting its location on failure."""
    try:
        doc = json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise InvalidRecord(f"{path.name}: {error}") from error
    if not isinstance(doc, dict):
        raise InvalidRecord(f"{kind.name}: top level must be an object")
    return doc


def validate_record_document(kind: RecordFormat, data: bytes, path: Path) -> dict:
    """Decode an envelope at its current version without adapting older data."""
    return _validate(kind, record_json(kind, data, path))


def decode_record(kind: RecordFormat, data: bytes, path: Path) -> tuple[dict, int | None]:
    """Return the decoded record and the version of an older representation, if used."""
    doc = record_json(kind, data, path)
    if "format" in doc:
        version = doc.get("version")
        upgrade = kind.previous_versions.get(version) if type(version) is int else None
        if doc["format"] == kind.name and upgrade is not None:
            _validate(replace(kind, version=version), doc)
            current = {**doc, "version": kind.version, "body": upgrade(doc["body"])}
            return _validate(kind, current), version
        return _validate(kind, doc), None
    version = doc.get("version", kind.default_legacy_version)
    if type(version) is not int or version not in kind.legacy:
        raise UnsupportedRecord(f"{kind.name}: unsupported legacy version {version!r}")
    created = doc.get("created") or doc.get("created_utc") or doc.get("opened_at")
    try:
        created = _timestamp(created) if isinstance(created, str) else None
    except ValueError:
        created = None
    if created is None:
        created = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    body = kind.legacy[version](doc)
    return record_document(kind, body, created=created), version


def read_record(path: str | Path, kind: RecordFormat, *, contents: bytes | None = None) -> dict:
    """Read or adapt a project record without changing anything on disk."""
    path = Path(path)
    doc, _ = decode_record(kind, read_bytes(path) if contents is None else contents, path)
    return doc


def write_record(path: str | Path, kind: RecordFormat, body: dict, *, root: str | Path | None = None,
                 created: str | None = None, inputs: Sequence[dict] = (), attachments=None,
                 backup_previous: bool = False) -> Path:
    """Preserve the legacy version and, when requested, back up the current record before writing."""
    path = Path(path)
    doc = record_document(kind, body, created=created, inputs=inputs)
    with project_writer(root if root is not None else path.parent):
        preserve_legacy_record(path, kind, attachments=attachments)
        if backup_previous and path.is_file():
            backup = previous_record_path(path)
            copy_atomic(path, backup)
        return write_json_atomic(path, doc, sync=True)



def previous_record_path(path: Path) -> Path:
    """Locate a backup of the previous record contents."""
    return path.with_name(path.name + ".bak")


def format_backup_path(path: Path, version: int) -> Path:
    """Locate the original record kept during a format change."""
    return path.with_suffix(f".v{version}.bak.json")


def record_backup_paths(path: Path, kind: RecordFormat) -> tuple[Path, ...]:
    """List the previous record and the originals of earlier formats."""
    return previous_record_path(path), *(format_backup_path(path, version) for version in kind.legacy)


def preserve_legacy_record(path: Path, kind: RecordFormat, *, attachments=None) -> None:
    """Validate and back up the previous record while the caller holds the writer lock."""
    try:
        old = path.read_bytes()
    except FileNotFoundError:
        return
    _, version = decode_record(kind, old, path)
    if version is None:
        return
    backup = format_backup_path(path, version)
    if backup.exists() and backup.read_bytes() != old:
        raise ValueError(f"{path.name}: migration backup already holds different data")
    if attachments is not None:
        from cloudet.data.record_backups import backup_attachments

        backup_attachments(path, backup, attachments)
    if not backup.exists():
        write_atomic(backup, lambda handle: handle.write(old), sync=True)
