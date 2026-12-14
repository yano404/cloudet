"""Recorded files that share the device-position catalogue."""

from pathlib import Path

from cloudet.data.formats import MARKERS, REFERENCES, SCANS
from cloudet.data.markers import markers_path
from cloudet.data.records import previous_record_path
from cloudet.data.references import interrupted_reference_path, references_path
from cloudet.data.scans import scans_path


_POSITION_RECORDS = ((scans_path, SCANS), (markers_path, MARKERS), (references_path, REFERENCES))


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
