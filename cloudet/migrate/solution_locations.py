"""Move saved solution records into the current catalogue without losing originals."""

from pathlib import Path

from cloudet.data.files import read_bytes
from cloudet.data.formats import SOLUTION, SOLUTION_NAMES, validate_payload
from cloudet.data.osfiles import glob_files
from cloudet.data.project_updates import project_update
from cloudet.data.records import write_record
from cloudet.data.solutions import NAMES_FILE, solutions_dir
from cloudet.migrate.record_conversion import decode_conversion_record


def unmoved_solution_records(root: Path):
    """Identify saved solutions and display names still at their earlier locations."""
    folder = root / "objects"
    current = solutions_dir(root)
    records = {
        source: (current / source.name, SOLUTION)
        for source in sorted(glob_files(folder / "runs", "*.json"))
        if source.is_file() and source.name != NAMES_FILE and not source.name.endswith(".bak.json")
    }
    names = folder / "run_names.json"
    if names.is_file():
        records[names] = (current / NAMES_FILE, SOLUTION_NAMES)
    return {source: (target, kind) for source, (target, kind) in records.items() if not target.is_file()}


def migrate_solution_locations(root: Path, *, dry_run: bool) -> tuple[Path, ...]:
    """Copy earlier solution records where no current record takes precedence."""
    prepared = []
    for source, (target, kind) in unmoved_solution_records(root).items():
        if not source.resolve().is_relative_to(root) or not target.resolve().is_relative_to(root):
            raise ValueError(f"{source.name}: the solution record points outside the project")
        document, _ = decode_conversion_record(kind, read_bytes(source), source)
        payload = validate_payload(source, kind, document["body"], units=document["units"], version=document["version"])
        if kind is SOLUTION and payload.get("id") != source.stem:
            raise ValueError(f"{source.name}: the solution ID differs from its filename")
        prepared.append((target, kind, document))
    targets = tuple(target for target, _, _ in prepared)
    if targets and not dry_run:
        with project_update(root, targets):
            for target, kind, document in prepared:
                write_record(target, kind, document["body"], root=root, created=document["created"],
                             inputs=document["inputs"])
    return targets
