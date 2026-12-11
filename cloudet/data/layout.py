"""Project folders for each scan's recorded Mark work."""

from pathlib import Path


SCANS_SUBDIR = "scans"


def scan_dir(root: str | Path, scan_id: str) -> Path:
    """Return the folder holding a scan's groups and cache."""
    return Path(root) / SCANS_SUBDIR / scan_id
