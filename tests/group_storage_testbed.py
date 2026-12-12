"""Saved groups and inspection helpers for publication tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from cloudet.data.mark_planes import files as group_files
from cloudet.mark.plane_model import DiskPlaneRepository, ProjectModel
from support import read_project_json


GROUP_POINTS = np.random.default_rng(0).normal(size=(80, 3))


def open_saved_scan(root: Path) -> ProjectModel:
    m = ProjectModel(DiskPlaneRepository(root, points_for=lambda sid: GROUP_POINTS))
    m.open_scan("s1")
    return m


def write_group_records(root: Path, n_groups: int = 3) -> Path:
    m = open_saved_scan(root)
    for k in range(n_groups):
        m.add_plane(np.arange(10 * k, 10 * k + 10))
    m.save()
    return root / "scans" / "s1" / "planes"


def file_snapshot(gdir: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(gdir.iterdir())}


def group_record(gdir: Path, gid: int) -> dict:
    return read_project_json(gdir / f"plane_{gid:03d}.json")


def attachment_names(gdir: Path, gid: int) -> set[str]:
    d = group_record(gdir, gid)
    names = {d["ply_file"], d["indices_file"]}
    for kind in ("planes", "circles"):
        for e in (d.get("fit") or {}).get(kind) or []:
            names.add(e.get("inlier_indices_file"))
    return {n for n in names if n}


def group_id_from_filename(name: str) -> int | None:
    """The group id of a file cloudet writes (canonical names only), else None."""
    n = group_files.parse_name(name)
    return None if n is None else n.plane_id


def owned_files(gdir: Path, gid: int) -> set[str]:
    return {p.name for p in gdir.iterdir() if group_id_from_filename(p.name) == gid}


def assert_group_complete(gdir: Path, gid: int) -> None:
    """The group's json names existing files, and nothing else of the group is there."""
    ref = attachment_names(gdir, gid)
    assert all((gdir / n).is_file() for n in ref), ref
    assert owned_files(gdir, gid) == ref | {f"plane_{gid:03d}.json"}


def load_group_regions(root: Path) -> dict[int, np.ndarray]:
    return {g.id: g.indices for g in DiskPlaneRepository(root).load("s1").planes}


class Crash(BaseException):
    """A stop no handler catches (power cut, kill): nothing after it runs."""
