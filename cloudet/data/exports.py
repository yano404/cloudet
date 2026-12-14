"""Validate and publish files written to a user-selected destination."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import (
    json_digest, project_writer, publish_generation, read_bytes, track_publications, write_json_atomic,
)
from cloudet.data.formats import load_payload
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.data.records import RecordFormat, read_record, record_document, record_json, validate_envelope


_PROJECT_FOLDERS = {"cache", "groups", "measure", "objects", "planes", "ply", "reduction", "registration", "scans"}
_PROJECT_RECORDS = {"manifest.json", "mark_plane_conversion.json", "scans.json", "settings.json"}


EXPORT_CONVERSION_SOURCE = "export_conversion_source"


def export_record_format(kind: str) -> RecordFormat:
    """Use the common header for the named type of export."""
    return RecordFormat(f"cloudet.export.{kind}", 1)


def export_destination(path: Path, project: Path, protected: Sequence[Path]) -> Path:
    """Resolve once and reserve the project records for their own writers."""
    target = path.resolve()
    project = project.resolve()
    history = operation_history_path(project)
    if target == history.resolve() or (target.parent == project and target.name.casefold() == history.name):
        raise CalculationRefused("Choose a file outside the project records.")
    if target.is_relative_to(project):
        relative = target.relative_to(project)
        if (not relative.parts or relative.parts[0] in _PROJECT_FOLDERS
                or relative.parts[0].startswith((".cloudet", ".before-", ".groups-old")) or relative.name in _PROJECT_RECORDS):
            raise CalculationRefused("Choose a file outside the project records.")
    if any(target == record.resolve() for record in protected):
        raise CalculationRefused("Choose a file outside the project records.")
    return target


def export_directory(path, project):
    """Create a chosen export folder only after protecting project records."""
    directory = export_destination(Path(path), Path(project), ())
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@dataclass(frozen=True)
class ExportFile:
    """A destination, a writer and a check for an earlier export of this kind."""

    path: Path
    write: Callable[[Path], None]
    check: Callable[[Path], None]


def _require_same_export(target: Path, kind: RecordFormat) -> None:
    try:
        read_record(target, kind)
    except (OSError, ValueError) as error:
        raise CalculationRefused(f"{target.name} is not an existing {kind.name} export. Choose a new file.") from error


def json_export(path, kind, body, *, inputs=()):
    """Prepare a versioned JSON export and recognize its earlier version."""
    record_format = export_record_format(kind)
    document = record_document(record_format, body, inputs=inputs)
    return ExportFile(Path(path), lambda target: write_json_atomic(target, document, mkdir=False, sync=True),
                      lambda target: _require_same_export(target, record_format))


def identified_export(path, write, *, prefix: bytes, companion: ExportFile | None = None):
    """Recognize a text, CSV, or image export by its header and optional companion."""
    def check(target):
        with target.open("rb") as stream:
            if stream.read(len(prefix)) != prefix:
                raise CalculationRefused(f"{target.name} is not an existing matching export. Choose a new file.")
        if companion is not None:
            companion.check(companion.path.resolve())
    return ExportFile(Path(path), write, check)


def _check_existing(export, target):
    if target.exists():
        export.check(target)


def publish_exports(exports: Sequence[ExportFile], *, project, inputs=(), protected=()):
    """Stage exports and publish their siblings together after checking every destination."""
    root = Path(project)
    protected = (*protected, *(root / row["path"] for row in inputs))
    targets = tuple(export_destination(export.path, root, protected) for export in exports)
    if not targets or len(set(targets)) != len(targets) or len({path.parent for path in targets}) != 1:
        raise CalculationRefused("Choose distinct export paths in the same folder.")
    directory = targets[0].parent
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    with project_writer(directory):
        recover_project_update(directory)
        for export, target in zip(exports, targets):
            _check_existing(export, target)
        with TemporaryDirectory(prefix=".cloudet-export-", dir=directory) as staging:
            staged = []
            for export, target in zip(exports, targets):
                prepared = Path(staging) / target.name
                export.write(prepared)
                staged.append((prepared, target))
            checks = dict(zip(targets, exports))

            def recheck(_prepared, target):
                if target in checks:
                    _check_existing(checks[target], target)

            with project_update(directory, targets), track_publications(recheck):
                publish_generation(staged)
    return targets


def write_export(path, kind, body, *, project, inputs=()):
    """Publish a single versioned export while protecting its project and inputs."""
    publish_exports((json_export(path, kind, body, inputs=inputs),), project=project, inputs=inputs)
    return Path(path)


def write_export_set(outputs, *, project, protected=()):
    """Attach the same publication identity to a related set of JSON exports."""
    outputs = tuple(outputs)
    publication = json_digest([(kind, body) for _, kind, body in outputs])
    records = tuple(json_export(path, kind, {**body, "publication": publication}) for path, kind, body in outputs)
    return publish_exports(records, project=project, protected=protected)


def read_export_or_record(path: str | Path, kind: str, record: RecordFormat) -> dict:
    """Read a CLI export or the equivalent project record at an explicit path."""
    path = Path(path)
    contents = read_bytes(path)
    document = export_record(path, kind, contents)
    return load_payload(path, record, contents=contents) if document is None else document["body"]


def export_record(path: Path, kind: str, contents: bytes) -> dict | None:
    """Read the checked envelope if the file is an export of this kind."""
    export = export_record_format(kind)
    document = record_json(export, contents, path)
    if document.get("format") == export.name:
        return validate_envelope(export, document)
    return None
