"""Read and publish current project record envelopes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import content_digest, copy_atomic, json_digest, project_writer, read_bytes, write_json_atomic
from cloudet.data.osfiles import glob_files


class InvalidRecord(CalculationRefused):
    """The saved record does not follow its declared format."""


class UnsupportedRecord(InvalidRecord):
    """The record belongs to a different format or requires a newer reader."""


@dataclass(frozen=True)
class RecordFormat:
    name: str
    version: int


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


def conversion_origin(role, path, body, original):
    """Record the source bytes and resulting values of a format-only conversion."""
    return {**record_input(role, path.name, original), "body_digest": json_digest(body)}


def original_record_digest(path, kind, contents, role):
    """Return the source identity only while the converted body still agrees."""
    document = read_record(path, kind, contents=contents)
    entry = next((row for row in document["inputs"] if row["role"] == role), None)
    if entry is not None and entry.get("body_digest") == json_digest(document["body"]):
        return entry["digest"]
    return None


def edit_timestamp() -> str:
    """Return the current UTC time at the precision used by edit histories."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def edit_entry(operation, target, before, after, at=None):
    """Describe an edit with the original and replacement values."""
    return {"at": at or edit_timestamp(), "op": operation, "target": target, "before": before, "after": after}


def record_timestamp(value: str | None) -> str:
    """Return a record time normalized to UTC."""
    stamp = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("record creation time must include its UTC offset")
    return stamp.astimezone(timezone.utc).isoformat()


def record_document(kind: RecordFormat, body: dict, *, created: str | None = None, units: str = "mm",
                    inputs: Sequence[dict] = ()) -> dict:
    """Build and validate a record's header and payload for later publication."""
    document = {"format": kind.name, "version": kind.version, "units": units, "created": record_timestamp(created),
                "inputs": list(inputs), "body": body}
    return validate_envelope(kind, document)


def validate_envelope(kind: RecordFormat, doc: dict) -> dict:
    """Check the format, version, units and provenance of an envelope."""
    if "format" not in doc:
        raise UnsupportedRecord(f"{kind.name}: missing record header. Run cloudet migrate before opening this record.")
    if doc.get("format") != kind.name:
        raise UnsupportedRecord(f"expected {kind.name}, found {doc.get('format')!r}")
    version = doc.get("version")
    if type(version) is int and version < kind.version:
        raise UnsupportedRecord(f"{kind.name}: unsupported version {version}. Run cloudet migrate before opening it.")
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
    return validate_envelope(kind, record_json(kind, data, path))


def read_record(path: str | Path, kind: RecordFormat, *, contents: bytes | None = None) -> dict:
    """Read a current project record without changing anything on disk."""
    path = Path(path)
    return validate_record_document(kind, read_bytes(path) if contents is None else contents, path)


def require_current_record(path: Path, kind: RecordFormat) -> None:
    """Refuse to replace an incompatible record while allowing a new one."""
    try:
        read_record(path, kind)
    except FileNotFoundError:
        pass


def write_record(path: str | Path, kind: RecordFormat, body: dict, *, root: str | Path | None = None,
                 created: str | None = None, inputs: Sequence[dict] = (),
                 backup_previous: bool = False) -> Path:
    """Publish a current record, optionally copying the previous one first."""
    path = Path(path)
    doc = record_document(kind, body, created=created, inputs=inputs)
    with project_writer(root if root is not None else path.parent):
        require_current_record(path, kind)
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


def conversion_backup_path(path: Path, contents: bytes, version=None) -> Path:
    """Keep a conversion source independently of previous editor saves."""
    if version is not None:
        return format_backup_path(path, version)
    return path.with_suffix(f".source-{content_digest(contents)}.bak.json")


def record_backup_paths(path: Path) -> tuple[Path, ...]:
    """List the previous record and the originals kept by format conversion."""
    filename = re.compile(re.escape(path.stem) + r"\.(?:v\d+|source-[0-9a-f]{64})\.bak\.json")
    archives = [candidate for candidate in glob_files(path.parent, path.stem + ".*.bak.json")
                if filename.fullmatch(candidate.name)]
    return previous_record_path(path), *sorted(archives)
