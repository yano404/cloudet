"""Update saved results after the records they read have been converted."""

from pathlib import Path

from cloudet.data.files import read_bytes
from cloudet.data.formats import SOLUTION, TRANSFORMS
from cloudet.data.project_updates import project_update
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.migrate.fitted_photo_versions import migrate_adjustment_document
from cloudet.migrate.measurement_versions import migrate_measurement_document
from cloudet.migrate.point_receipts import PointReceiptConversion
from cloudet.migrate.record_conversion import decode_conversion_record, publish_conversion
from cloudet.migrate.record_locations import project_records
from cloudet.migrate.solution_versions import migrate_solution_document


def migrate_result_versions(root: Path, *, dry_run: bool, preview=None) -> tuple[Path, ...]:
    """Preserve the proofs of input identity for all recognized saved results."""
    changes = []
    points = PointReceiptConversion(root)
    for path, kind in project_records(root):
        if kind not in (TRANSFORMS, SOLUTION, MEASURE_RESULTS):
            continue
        if path.resolve() != path:
            raise ValueError(f"{path.name}: the saved result points outside its record location")
        prospective = None if preview is None else preview.get(path)
        contents = read_bytes(path) if prospective is None else prospective.converted
        document, version = decode_conversion_record(kind, contents, path)
        if kind is TRANSFORMS:
            updated = migrate_adjustment_document(root, path, document, preview=preview)
        elif kind is SOLUTION:
            updated = migrate_solution_document(root, document, preview=preview)
        else:
            rebased = migrate_measurement_document(root, document, preview=preview) or document
            inputs = [points.upgrade_point_receipt(entry) for entry in rebased["inputs"]]
            updated = {**rebased, "inputs": inputs} if inputs != document["inputs"] else None
        if updated is not None:
            changes.append((path, kind, updated, version))
    targets = tuple(path for path, _, _, _ in changes)
    if not dry_run and targets:
        with project_update(root, targets):
            for path, kind, document, version in changes:
                points.verify_converted_sources()
                publish_conversion(path, kind, document, version)
    return targets
