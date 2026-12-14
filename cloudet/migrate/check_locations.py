"""Index earlier Check records by adjustment identity."""

from pathlib import Path

from cloudet.data.checks import leave_one_out_path
from cloudet.data.files import read_bytes
from cloudet.data.formats import CHECK, validate_payload
from cloudet.data.osfiles import glob_files
from cloudet.data.project_updates import project_update
from cloudet.data.records import write_record
from cloudet.data.registration_files import CHECK_FILENAME, previous_dir, registration_dir
from cloudet.migrate.record_conversion import decode_conversion_record


def require_consistent_check_index(root: Path) -> None:
    """Refuse conversion before rewriting a Check whose saved ID disagrees with its name."""
    directory = registration_dir(root) / "checks"
    for path in sorted(glob_files(directory, "leave_one_out_*.json")):
        if path.name.endswith(".bak.json") or not path.resolve().is_relative_to(root) or not path.is_file():
            continue
        try:
            document, _ = decode_conversion_record(CHECK, read_bytes(path), path)
            payload = validate_payload(path, CHECK, document["body"])
        except (OSError, ValueError, TypeError, KeyError):
            # The format conversion reports unreadable records with their decoding errors.
            continue
        identity = payload.get("adjustment_id")
        try:
            expected = leave_one_out_path(root, identity)
        except ValueError:
            expected = None
        if expected != path:
            raise ValueError(f"{path.relative_to(root)} holds the Check for adjustment {identity!r}. "
                             "Conversion requires the filename and adjustment ID to agree.")


def migrate_check_locations(root: Path, *, dry_run: bool) -> tuple[Path, ...]:
    """Copy the first Check for each adjustment without replacing its indexed copy."""
    folder = registration_dir(root)
    sources = (folder / CHECK_FILENAME, previous_dir(root) / CHECK_FILENAME,
               *sorted(glob_files(folder, "leave_one_out_*.json")))
    prepared = {}
    for source in sources:
        if not source.is_file() or source.name.endswith(".bak.json"):
            continue
        if not source.resolve().is_relative_to(root):
            raise ValueError(f"{source.name}: the Check record points outside the project")
        document, _ = decode_conversion_record(CHECK, read_bytes(source), source)
        payload = validate_payload(source, CHECK, document["body"])
        try:
            target = leave_one_out_path(root, payload.get("adjustment_id"))
        except ValueError:
            continue
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"{target.name}: the Check index points outside the project")
        if not target.exists():
            prepared.setdefault(target, document)
    targets = tuple(prepared)
    if targets and not dry_run:
        with project_update(root, targets):
            for target, document in prepared.items():
                write_record(target, CHECK, document["body"], root=root, created=document["created"],
                             inputs=document["inputs"])
    return targets
