"""Headers for JSON exported to a user-selected path."""

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import json_digest, project_writer, publish_generation, read_json, track_publications, write_json_atomic
from cloudet.data.formats import load_payload
from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.data.records import RecordFormat, read_record, record_document


def _export_format(kind: str) -> RecordFormat:
    return RecordFormat(f"cloudet.export.{kind}", 1)


def export_destination(path: Path, project: Path, protected: Sequence[Path]) -> Path:
    """Resolve once and reserve the project records for their own writers."""
    target = path.resolve()
    if target.is_relative_to(project):
        relative = target.relative_to(project)
        if (not relative.parts
                or relative.parts[0] in {"objects", "registration", "scans", "ply"}
                or relative.parts[0].startswith(".cloudet")
                or relative.name in {"manifest.json", "scans.json", "settings.json"}):
            raise CalculationRefused("Choose a file outside the project records.")
    if any(target == record.resolve() for record in protected):
        raise CalculationRefused("Choose a file outside the project records.")
    return target


def _require_same_export(target: Path, kind: RecordFormat) -> None:
    try:
        read_record(target, kind)
    except FileNotFoundError:
        return
    except (OSError, ValueError) as error:
        raise CalculationRefused(f"{target.name} is not an existing {kind.name} export. Choose a new file.") from error


def check_export_destination(path, kind, project, protected=()):
    """Check that a user-chosen export can replace only a file of the same kind."""
    target = export_destination(Path(path), Path(project), protected)
    _require_same_export(target, _export_format(kind))
    return target


def write_export(path: str | Path, kind: str, body: dict, *, inputs: Sequence[dict] = (),
                 project: Path | None = None, protected: Sequence[Path] = ()) -> Path:
    """Write a versioned export with optional protection of project and input records."""
    path = Path(path)
    record_format = _export_format(kind)
    document = record_document(record_format, body, inputs=inputs)
    if project is None:
        write_json_atomic(path.resolve(), document, mkdir=False)
        return path
    target = check_export_destination(path, kind, project, protected)
    with track_publications(lambda _staged, destination: _require_same_export(destination, record_format)):
        write_json_atomic(target, document, mkdir=False)
    return path


def write_export_set(outputs, *, project, protected=()):
    """Publish related exports as one recoverable operation in their destination folder."""
    outputs = tuple((Path(path), kind, body) for path, kind, body in outputs)
    paths = tuple(export_destination(path, Path(project), protected) for path, _, _ in outputs)
    if not paths or len(set(paths)) != len(paths) or len({path.parent for path in paths}) != 1:
        raise CalculationRefused("Choose distinct export paths in the same folder.")
    directory = paths[0].parent
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    publication = json_digest([(kind, body) for _, kind, body in outputs])
    records = tuple((path, _export_format(kind), {**body, "publication": publication})
                    for path, (_, kind, body) in zip(paths, outputs))
    with project_writer(directory):
        recover_project_update(directory)
        for path, kind, _ in records:
            _require_same_export(path, kind)
        with TemporaryDirectory(prefix=".cloudet-export-", dir=directory) as staging:
            staged = []
            for path, kind, body in records:
                prepared = Path(staging) / path.name
                write_json_atomic(prepared, record_document(kind, body), mkdir=False, sync=True)
                staged.append((prepared, path))
            with project_update(directory, paths):
                publish_generation(staged)
    return paths


def read_export_or_record(path: str | Path, kind: str, record: RecordFormat) -> dict:
    """Read a CLI export or the equivalent project record at an explicit path."""
    path = Path(path)
    export = _export_format(kind)
    document = read_json(path)
    if isinstance(document, dict) and document.get("format") == export.name:
        return read_record(path, export)["body"]
    return load_payload(path, record)
