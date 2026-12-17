"""Read and publish current project record envelopes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import (
    content_digest, copy_atomic, is_sha256_digest, json_file_bytes, project_writer, read_bytes, write_atomic,
    write_json_atomic,
)


class InvalidRecord(CalculationRefused):
    """The saved record does not follow its declared format."""


class UnsupportedRecord(InvalidRecord):
    """The record belongs to a different format or requires a newer reader."""


def is_nonblank_string(value) -> bool:
    """Check for a stored string containing more than whitespace."""
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class RecordFormat:
    name: str
    version: int
    header_metadata_only: bool = field(default=False, compare=False, repr=False, kw_only=True)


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
    """Wrap the body in a validated header with its provenance."""
    document = {"format": kind.name, "version": kind.version, "units": units, "created": record_timestamp(created),
                "inputs": list(inputs), "body": body}
    return validate_envelope(kind, document)


def validate_envelope(kind: RecordFormat, doc: dict) -> dict:
    """Check the format, version, units and provenance of an envelope."""
    if "format" not in doc:
        raise UnsupportedRecord(f"{kind.name}: missing record header.")
    if doc.get("format") != kind.name:
        raise UnsupportedRecord(f"expected {kind.name}, found {doc.get('format')!r}")
    version = doc.get("version")
    if type(version) is int and version < kind.version:
        raise UnsupportedRecord(f"{kind.name}: unsupported version {version}.")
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
    body = doc.get("body")
    if not isinstance(body, dict) or not isinstance(doc.get("inputs"), list):
        raise InvalidRecord(f"{kind.name}: body must be an object and inputs must be a list")
    if kind.header_metadata_only:
        if "version" in body:
            raise UnsupportedRecord(f"{kind.name}: the record format version belongs in the header.")
        if {"units", "legacy_units"} & body.keys():
            raise UnsupportedRecord(f"{kind.name}: project records require mm units in the record header.")
    for rec in doc["inputs"]:
        fields = ("role", "path", "algorithm", "digest")
        if not isinstance(rec, dict) or any(not isinstance(rec.get(k), str) or not rec[k] for k in fields):
            raise InvalidRecord(f"{kind.name}: invalid input provenance")
        if "present" in rec and type(rec["present"]) is not bool:
            raise InvalidRecord(f"{kind.name}: input presence must be boolean")
        path = rec["path"]
        if PurePosixPath(path).is_absolute() or PureWindowsPath(path).drive or "\\" in path:
            raise InvalidRecord(f"{kind.name}: expected a project-relative input path")
        if rec["algorithm"] != "sha256" or not is_sha256_digest(rec["digest"]):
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
    with _record_writer(path, kind, root, backup_previous):
        return write_json_atomic(path, doc, sync=True)


class PreparedRecord:
    """A current record serialized for its destination before its dependencies are published."""

    def __init__(self, path: Path, kind: RecordFormat, body: dict, *, root, created=None, inputs=()):
        document = record_document(kind, body, created=created, inputs=inputs)
        self._path = path
        self._kind = kind
        self._root = root
        self._contents = json_file_bytes(document)

    @property
    def contents(self) -> bytes:
        """Return the bytes that will be published."""
        return self._contents

    @property
    def inputs(self) -> tuple[dict, ...]:
        """Read the provenance from the same bytes that will be published."""
        return tuple(validate_record_document(self._kind, self.contents, self._path)["inputs"])

    def for_related_record(self, path: Path, extra_input: dict) -> PreparedRecord:
        """Prepare the same body at a new destination with one more input receipt."""
        document = validate_record_document(self._kind, self.contents, self._path)
        return PreparedRecord(path, self._kind, document["body"], root=self._root,
                              created=document["created"], inputs=(*document["inputs"], extra_input))

    def publish(self) -> Path:
        """Publish these bytes to their destination under the ordinary record writer lock."""
        with _record_writer(self._path, self._kind, self._root, False):
            return write_atomic(self._path, lambda handle: handle.write(self.contents), sync=True)


@contextmanager
def _record_writer(path, kind, root, backup_previous):
    with project_writer(root if root is not None else path.parent):
        require_current_record(path, kind)
        if backup_previous and path.is_file():
            backup = previous_record_path(path)
            copy_atomic(path, backup)
        yield



def previous_record_path(path: Path) -> Path:
    """Locate a backup of the previous record contents."""
    return path.with_name(path.name + ".bak")
