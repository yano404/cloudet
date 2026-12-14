"""Recorded files that share the device-position catalogue."""

from pathlib import Path

from cloudet.data.calculation_values import VALUE_VERSION, calculation_input_version
from cloudet.data.files import read_bytes
from cloudet.data.formats import MARKERS, REFERENCES, SCANS
from cloudet.data.markers import markers_path
from cloudet.data.record_backups import backup_contents, position_backup_path
from cloudet.data.records import previous_record_path, validate_record_document
from cloudet.data.references import interrupted_reference_path, references_path
from cloudet.data.scans import scans_path


_POSITION_RECORDS = ((scans_path, SCANS), (markers_path, MARKERS), (references_path, REFERENCES))


POSITION_VERSIONS_ROLE = "position_input_versions"  # Provenance of the named links before conversion.


def position_record_paths(root: str | Path) -> tuple[Path, ...]:
    """Return the scan and observation records that share position identifiers."""
    return tuple(locate(root) for locate, _ in _POSITION_RECORDS)



def cone_update_paths(root: str | Path) -> tuple[Path, ...]:
    """Include the observation files and any backups replaced by their writers."""
    markers = markers_path(root)
    return markers, previous_record_path(markers), references_path(root), interrupted_reference_path(root)


def position_update_paths(root: str | Path) -> tuple[Path, ...]:
    """Include all records written when a position and its observations change."""
    return scans_path(root), *cone_update_paths(root)

def position_record_format(root: Path, path: Path):
    """Identify a record that uses the position catalogue."""
    return next((kind for locate, kind in _POSITION_RECORDS if locate(root) == path), None)


def same_converted_position_input(root, relative, data, expected, *, measurement=False, acquisition=False):
    """Match proper archived versions only while their converted calculation values still agree."""
    if data is None or not isinstance(expected, str):
        return False
    root = Path(root)
    path = root / relative
    kind = position_record_format(root, path)
    if kind is None:
        return False
    backup = position_backup_path(path)
    try:
        original = read_bytes(backup)
    except FileNotFoundError:
        return False
    archived = backup_contents(backup, kind, original=original)
    if archived == original:
        return False
    document = validate_record_document(kind, archived, backup)
    entry = next((row for row in document["inputs"] if row["role"] == POSITION_VERSIONS_ROLE), None)
    if entry is None or not _recorded_version(entry, expected, acquisition=acquisition):
        return False
    return (calculation_input_version(root, relative, data, measurement=measurement, acquisition=acquisition)
            == calculation_input_version(root, relative, archived, measurement=measurement, acquisition=acquisition))


def _recorded_version(entry, expected, *, acquisition):
    if expected.startswith(VALUE_VERSION):
        key = "acquisition_version" if acquisition else "observation_version"
        return entry.get(key) == expected
    return expected in entry.get("file_versions", ())
