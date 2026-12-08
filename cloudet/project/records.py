"""Versioned project records and their on-save migration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

from cloudet.project.files import content_digest, project_writer, read_bytes, write_atomic, write_json_atomic


class UnsupportedRecord(ValueError):
    """The record belongs to a different format or requires a newer reader."""


@dataclass(frozen=True)
class RecordFormat:
    name: str
    version: int
    legacy: Mapping[int, Callable[[dict], dict]] = field(default_factory=dict)
    default_legacy_version: int = 1


def record_input(role: str, path: str, data: bytes) -> dict:
    """Provenance of the bytes actually used in producing a record."""
    return {"role": role, "path": path, "algorithm": "sha256", "digest": content_digest(data)}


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
        raise ValueError(f"{kind.name}: expected units mm")
    try:
        created = doc["created"]
        stamp = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except (AttributeError, KeyError, ValueError) as error:
        raise ValueError(f"{kind.name}: invalid creation time") from error
    if stamp.utcoffset() != timedelta(0):
        raise ValueError(f"{kind.name}: creation time must be in UTC")
    if not isinstance(doc.get("body"), dict) or not isinstance(doc.get("inputs"), list):
        raise ValueError(f"{kind.name}: body must be an object and inputs must be a list")
    for rec in doc["inputs"]:
        fields = ("role", "path", "algorithm", "digest")
        if not isinstance(rec, dict) or any(not isinstance(rec.get(k), str) or not rec[k] for k in fields):
            raise ValueError(f"{kind.name}: invalid input provenance")
        path = rec["path"]
        if PurePosixPath(path).is_absolute() or PureWindowsPath(path).drive or "\\" in path:
            raise ValueError(f"{kind.name}: expected a project-relative input path")
        if (rec["algorithm"] != "sha256" or len(rec["digest"]) != 64
                or any(c not in "0123456789abcdef" for c in rec["digest"])):
            raise ValueError(f"{kind.name}: invalid SHA-256 digest")
    return doc


def _decode(kind: RecordFormat, data: bytes, path: Path) -> tuple[dict, int | None]:
    doc = json.loads(data.decode("utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError(f"{kind.name}: expected a JSON object")
    if "format" in doc:
        return _validate(kind, doc), None
    version = doc.get("version", kind.default_legacy_version)
    if type(version) is not int or version not in kind.legacy:
        raise UnsupportedRecord(f"{kind.name}: unsupported legacy version {version!r}")
    created = doc.get("created") or doc.get("created_utc") or doc.get("opened_at")
    if not isinstance(created, str):
        created = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    body = kind.legacy[version](doc)
    return record_document(kind, body, created=created), version


def read_record(path: str | Path, kind: RecordFormat) -> dict:
    """Read or adapt a project record without changing anything on disk."""
    path = Path(path)
    doc, _ = _decode(kind, read_bytes(path), path)
    return doc


def write_record(path: str | Path, kind: RecordFormat, body: dict, *, root: str | Path | None = None,
                 created: str | None = None, inputs: Sequence[dict] = ()) -> Path:
    """Validate the existing version, retain old bytes once, then publish the new record."""
    path = Path(path)
    doc = record_document(kind, body, created=created, inputs=inputs)
    with project_writer(root if root is not None else path.parent):
        try:
            old = path.read_bytes()
        except FileNotFoundError:
            pass
        else:
            _, version = _decode(kind, old, path)
            if version is not None:
                backup = path.with_suffix(f".v{version}.bak.json")
                if backup.exists():
                    if backup.read_bytes() != old:
                        raise ValueError(f"{path.name}: migration backup already holds different data")
                else:
                    write_atomic(backup, lambda handle: handle.write(old), sync=True)
        return write_json_atomic(path, doc, sync=True)
