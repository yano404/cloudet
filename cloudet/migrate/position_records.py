"""Read earlier position links for an explicit project conversion."""

from cloudet.data.formats import MARKERS, REFERENCES, SCANS
from cloudet.data.markers import markers_from_payload, markers_path
from cloudet.data.references import references_from_payload, references_path, prior_reference_version
from cloudet.data.scans import scans_from_payload, scans_path
from cloudet.migrate.marker_records import migrate_markers_doc
from cloudet.migrate.position_input_archives import complete_position_archives
from cloudet.migrate.position_links import migrate_position_links
from cloudet.migrate.record_conversion import load_conversion_payload


def migrate_position_records(root, *, dry_run, preview=None):
    """List or convert links using the same input forms as the project converter."""
    path = scans_path(root)
    scans = scans_from_payload(path, load_conversion_payload(path, SCANS)) if path.is_file() else None
    markers = _read_marker_positions(markers_path(root))
    references = _read_reference_positions(references_path(root), markers)
    updated = migrate_position_links(root, scans, markers, references, dry_run=dry_run, preview=preview)
    archived = complete_position_archives(root, scans, updated, dry_run=dry_run, preview=preview)
    return (*updated, *archived)


def _read_marker_positions(path):
    if not path.is_file():
        return None
    values = load_conversion_payload(path, MARKERS)
    return markers_from_payload(path, migrate_markers_doc(values) or values)


def _read_reference_positions(path, markers):
    if not path.is_file():
        return None
    values = load_conversion_payload(path, REFERENCES)
    if prior_reference_version(values, lambda: markers) is not None:
        raise ValueError("The reference points have an interrupted save. Recover it before converting positions.")
    return references_from_payload(values)
