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
    """Restore planes, circles, and their inliers from a saved group.

    Reuse ``files`` when already read. A damaged entity makes the group unreadable.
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

    local_of = None if group_indices is None else _group_index_lookup(group_indices)

    def _attach_inliers(entry: dict, src: np.ndarray | None) -> None:
        if src is None:
            return
        src = np.asarray(src, dtype=np.int64)
        entry["inlier_source"] = src
        entry["inlier_n"] = int(len(src))
        if local_of is not None:
            local = local_of(src)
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


def _group_index_lookup(group_indices):
    """Build a lazy lookup of source indices in a group, using the last repeated row."""
    indices = np.asarray(group_indices, dtype=np.int64)
    sorter = None
    ordered = None

    def local_of(source):
        nonlocal sorter, ordered
        if ordered is None:
            # Picks and merges usually already store ascending point indices.
            ascending = len(indices) < 2 or bool(np.all(indices[1:] > indices[:-1]))
            sorter = slice(None) if ascending else np.argsort(indices, kind="stable")
            ordered = indices[sorter]
        positions = np.searchsorted(ordered, source, side="right") - 1
        if len(source) and (positions.min() < 0 or not np.array_equal(ordered[np.maximum(positions, 0)], source)):
            return None
        if isinstance(sorter, slice):
            return positions.astype(np.int64, copy=False)
        return sorter[positions].astype(np.int64, copy=False)

    return local_of
