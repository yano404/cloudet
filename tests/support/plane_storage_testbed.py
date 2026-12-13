"""Saved planes and inspection helpers for publication tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from cloudet.data.mark_planes import files as plane_files
from cloudet.mark.plane_model import DiskPlaneRepository, ProjectModel
from tests.support.project_records import read_project_json


PLANE_POINTS = np.random.default_rng(0).normal(size=(80, 3))


def open_saved_scan(root: Path) -> ProjectModel:
    m = ProjectModel(DiskPlaneRepository(root, points_for=lambda sid: PLANE_POINTS))
    m.open_scan("s1")
    return m


def write_plane_records(root: Path, plane_count: int = 3) -> Path:
    m = open_saved_scan(root)
    for k in range(plane_count):
        m.add_plane(np.arange(10 * k, 10 * k + 10))
    m.save()
    return root / "scans" / "s1" / "planes"


def file_snapshot(plane_directory: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(plane_directory.iterdir())}


def plane_record(plane_directory: Path, plane_id: int) -> dict:
    return read_project_json(plane_directory / f"plane_{plane_id:03d}.json")


def attachment_names(plane_directory: Path, plane_id: int) -> set[str]:
    record = plane_record(plane_directory, plane_id)
    fit = record.get("fit") or {}
    entries = [fit.get("plane"), *fit.get("circles", [])]
    names = {record["ply_file"], record["indices_file"]}
    names.update(entry.get("inlier_indices_file") for entry in entries if entry)
    return {name for name in names if name}


def plane_id_from_filename(name: str) -> int | None:
    """The plane ID of a file cloudet writes (canonical names only), else None."""
    n = plane_files.parse_name(name)
    return None if n is None else n.plane_id


def owned_files(plane_directory: Path, plane_id: int) -> set[str]:
    return {p.name for p in plane_directory.iterdir() if plane_id_from_filename(p.name) == plane_id}


def assert_plane_complete(plane_directory: Path, plane_id: int) -> None:
    """The plane record names every attachment in its committed generation."""
    ref = attachment_names(plane_directory, plane_id)
    assert all((plane_directory / n).is_file() for n in ref), ref
    assert owned_files(plane_directory, plane_id) == ref | {f"plane_{plane_id:03d}.json"}


def load_plane_regions(root: Path) -> dict[int, np.ndarray]:
    return {g.id: g.indices for g in DiskPlaneRepository(root).load("s1").planes}


class Crash(BaseException):
    """A stop no handler catches (power cut, kill): nothing after it runs."""
