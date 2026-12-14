"""Read earlier position links for an explicit project conversion."""

from cloudet.data.formats import MARKERS, REFERENCES, SCANS
from cloudet.data.markers import markers_from_payload, markers_path
from cloudet.data.position_migration import migrate_positions
from cloudet.data.references import references_from_payload, references_path
from cloudet.data.scans import scans_from_payload, scans_path
from cloudet.migrate.record_conversion import load_conversion_payload


def migrate_position_records(root, *, dry_run):
    """List or convert links using the same input forms as the project converter."""
    load = _read_positions if dry_run else None
    return migrate_positions(root, dry_run=dry_run, read_positions=load)


def _read_positions(root):
    path = scans_path(root)
    if not path.is_file():
        return None, None, None
    scans = scans_from_payload(path, load_conversion_payload(path, SCANS))
    path = markers_path(root)
    markers = markers_from_payload(path, load_conversion_payload(path, MARKERS)) if path.is_file() else None
    path = references_path(root)
    references = references_from_payload(load_conversion_payload(path, REFERENCES)) if path.is_file() else None
    return scans, markers, references
