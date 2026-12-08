"""Headers for JSON exported to a user-selected path."""

from collections.abc import Sequence
from pathlib import Path

from cloudet.data.files import read_json, write_json_atomic
from cloudet.data.formats import load_payload
from cloudet.data.records import RecordFormat, read_record, record_document


def _export_format(kind: str) -> RecordFormat:
    return RecordFormat(f"cloudet.export.{kind}", 1)


def write_export(path: str | Path, kind: str, body: dict, *, inputs: Sequence[dict] = ()) -> Path:
    """Write a versioned export with the original payload in its body."""
    path = Path(path)
    document = record_document(_export_format(kind), body, inputs=inputs)
    write_json_atomic(path.resolve(), document, mkdir=False)
    return path


def read_export_or_record(path: str | Path, kind: str, record: RecordFormat) -> dict:
    """Read a CLI export or the equivalent project record at an explicit path."""
    path = Path(path)
    export = _export_format(kind)
    document = read_json(path)
    if isinstance(document, dict) and document.get("format") == export.name:
        return read_record(path, export)["body"]
    return load_payload(path, record)
