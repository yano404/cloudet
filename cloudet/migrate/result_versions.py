"""Update saved results after the records they read have been converted."""

from pathlib import Path

from cloudet.data.files import read_bytes
from cloudet.data.formats import SOLUTION, TRANSFORMS
from cloudet.data.project_updates import project_update
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.migrate.measurement_versions import migrate_measurement_document
from cloudet.migrate.observation_versions import migrate_observation_document
from cloudet.migrate.record_conversion import decode_conversion_record, publish_conversion
from cloudet.migrate.record_locations import project_records


def migrate_result_versions(root: Path, *, dry_run: bool) -> tuple[Path, ...]:
    """Preserve the proofs of input identity for all recognized saved results."""
    changes = []
    for path, kind in project_records(root):
        if kind not in (TRANSFORMS, SOLUTION, MEASURE_RESULTS):
            continue
        if path.resolve() != path:
            raise ValueError(f"{path.name}: the saved result points outside its record location")
        document, version = decode_conversion_record(kind, read_bytes(path), path)
        updated = (migrate_measurement_document(root, document) if kind is MEASURE_RESULTS
                   else migrate_observation_document(root, document, kind))
        if updated is not None:
            changes.append((path, kind, updated, version))
    targets = tuple(path for path, _, _, _ in changes)
    if not dry_run and targets:
        with project_update(root, targets):
            for path, kind, document, version in changes:
                publish_conversion(path, kind, document, version)
    return targets
