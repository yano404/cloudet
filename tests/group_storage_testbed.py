"""Saved groups and inspection helpers for publication tests."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from cloudet.data.group import files as group_files
from cloudet.mark.group_model import DiskGroupRepository, ProjectModel
from support import read_project_json


GROUP_POINTS = np.random.default_rng(0).normal(size=(80, 3))


def open_saved_scan(root: Path) -> ProjectModel:
    m = ProjectModel(DiskGroupRepository(root, points_for=lambda sid: GROUP_POINTS))
    m.open_scan("s1")
    return m


def write_group_records(root: Path, n_groups: int = 3) -> Path:
    m = open_saved_scan(root)
    for k in range(n_groups):
        m.add_group(np.arange(10 * k, 10 * k + 10))
    m.save()
    return root / "scans" / "s1" / "groups"


def file_snapshot(gdir: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(gdir.iterdir())}


def group_record(gdir: Path, gid: int) -> dict:
    return read_project_json(gdir / f"group_{gid:03d}.json")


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
    return None if n is None else n.gid


def owned_files(gdir: Path, gid: int) -> set[str]:
    return {p.name for p in gdir.iterdir() if group_id_from_filename(p.name) == gid}


def assert_group_complete(gdir: Path, gid: int) -> None:
    """The group's json names existing files, and nothing else of the group is there."""
    ref = attachment_names(gdir, gid)
    assert all((gdir / n).is_file() for n in ref), ref
    assert owned_files(gdir, gid) == ref | {f"group_{gid:03d}.json"}


def load_group_regions(root: Path) -> dict[int, np.ndarray]:
    return {g.id: g.indices for g in DiskGroupRepository(root).load("s1").groups}


def write_ungenerated_group(gdir: Path, gid: int, indices, *, circle_inliers=None) -> None:
    """A group as the folder-swap version wrote it: fixed names, missing keys when there are no inliers."""
    from cloudet.core.plyio import write_ply_xyz

    gdir.mkdir(parents=True, exist_ok=True)
    write_ply_xyz(gdir / f"group_{gid:03d}.ply", GROUP_POINTS[indices])
    np.save(gdir / f"group_{gid:03d}_indices.npy", np.asarray(indices, dtype=np.int64))
    circle = {"circle_index": 0, "center": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
    if circle_inliers is not None:
        np.save(gdir / f"group_{gid:03d}_cir0_indices.npy", np.asarray(circle_inliers, dtype=np.int64))
        circle |= {"inlier_indices_file": f"group_{gid:03d}_cir0_indices.npy", "inlier_n": len(circle_inliers)}
    doc = {"version": 1, "units": "mm", "group_id": gid, "name": f"G{gid}", "num_points": len(indices),
           "ply_file": f"group_{gid:03d}.ply", "indices_file": f"group_{gid:03d}_indices.npy",
           "fit": {"planes": [], "circles": [circle]}}
    (gdir / f"group_{gid:03d}.json").write_text(json.dumps(doc), encoding="utf-8")


class Crash(BaseException):
    """A stop no handler catches (power cut, kill): nothing after it runs."""
