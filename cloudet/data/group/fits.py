"""Load the fitted planes and circles of a group."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from cloudet.data.schema import (
    circle_from_json,
    circle_to_json,
    plane_from_json,
)
from cloudet.data.group.files import GroupFiles
from cloudet.data.group.storage import group_files_for_id


def load_group_fit(
    project_dir: str | Path,
    group_id: int,
    group_indices: np.ndarray | None = None,
    files: GroupFiles | None = None,
) -> dict | None:
    """Restore ``fit`` (planes and circles) from a saved group.

    Attaches each entity's inliers from the file its json names. Returns None
    when the group has no fit entities. An entity that cannot be read raises
    (the caller marks the whole group unreadable). ``files``: the group as
    already read (its json is not read again).
    """
    files = files if files is not None else group_files_for_id(project_dir, group_id)
    if files is None:
        return None
    fit = files.doc.get("fit")
    if not isinstance(fit, dict):
        return None

    def _stored(kind: str, index: int) -> np.ndarray | None:
        path = files.inliers.get((kind, int(index)))
        return None if path is None else np.load(path)

    gidx = None if group_indices is None else np.asarray(group_indices, dtype=np.int64)
    sorter = None  # stable argsort of gidx, made on first use

    def _local_of(src: np.ndarray) -> np.ndarray | None:
        """Positions of ``src`` in the group (the last one for repeated values); None if any is missing."""
        nonlocal sorter
        if sorter is None:
            # group indices are usually ascending already (picks, merges)
            ascending = len(gidx) < 2 or bool(np.all(gidx[1:] > gidx[:-1]))
            sorter = slice(None) if ascending else np.argsort(gidx, kind="stable")
        ordered = gidx[sorter]
        pos = np.searchsorted(ordered, src, side="right") - 1
        if len(src) and (pos.min() < 0 or not np.array_equal(ordered[np.maximum(pos, 0)], src)):
            return None
        if isinstance(sorter, slice):
            return pos.astype(np.int64, copy=False)
        return sorter[pos].astype(np.int64, copy=False)

    def _attach_inliers(entry: dict, src: np.ndarray | None) -> None:
        if src is None:
            return
        src = np.asarray(src, dtype=np.int64)
        entry["inlier_source"] = src
        entry["inlier_n"] = int(len(src))
        if gidx is not None:
            local = _local_of(src)
            if local is not None:
                entry["inlier_local"] = local

    planes: list[dict] = []
    raw_planes = fit.get("planes")
    if isinstance(raw_planes, list):
        for p in raw_planes:
            plane_from_json(p)  # raises: a group is never loaded with planes dropped
            entry = dict(p)
            pi = int(entry.get("plane_index", 0))
            _attach_inliers(entry, _stored("planes", pi))
            planes.append(entry)

    circles: list[dict] = []
    for c in fit.get("circles") or []:
        cir = circle_from_json(c)  # raises instead of dropping the circle
        entry = dict(c)
        entry.update(circle_to_json(cir))
        ci = int(entry.get("circle_index", 0))
        _attach_inliers(entry, _stored("circles", ci))
        circles.append(entry)

    if not planes and not circles:
        return None
    out: dict = {"planes": planes}
    if circles:
        out["circles"] = circles
    return out
