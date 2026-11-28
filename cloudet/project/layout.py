"""Where a multi-scan project keeps each scan's work: the phases and their folders.

``<root>/scans/<scan>/`` holds the Register phase (Mark's groups), ``<root>/measure/<scan>/`` the
Measure phase. The project layer owns this; registration reads it from here.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["MEASURE_SUBDIR", "PHASE_MEASURE", "PHASE_REGISTER", "SCANS_SUBDIR", "measure_dir", "phase_dir",
           "scan_dir"]

SCANS_SUBDIR = "scans"
MEASURE_SUBDIR = "measure"
PHASE_REGISTER = "register"
PHASE_MEASURE = "measure"


def scan_dir(root: str | Path, scan_id: str) -> Path:
    """``<root>/scans/<scan_id>/`` (Register phase)."""
    return Path(root) / SCANS_SUBDIR / scan_id


def measure_dir(root: str | Path, scan_id: str) -> Path:
    """``<root>/measure/<scan_id>/`` (Measure phase; no local cache/)."""
    return Path(root) / MEASURE_SUBDIR / scan_id


def phase_dir(root: str | Path, scan_id: str, phase: str) -> Path:
    """Per-scan project folder for ``phase`` (``register`` or ``measure``)."""
    if phase == PHASE_MEASURE:
        return measure_dir(root, scan_id)
    if phase == PHASE_REGISTER:
        return scan_dir(root, scan_id)
    raise ValueError(f"unknown phase {phase!r}")
