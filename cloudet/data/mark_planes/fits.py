"""Load the fitted planes and circles of a plane."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from cloudet.core.plyio import vertex_row_indices
from cloudet.data.schema import circle_from_json, circle_to_json
from cloudet.data.mark_planes.files import PlaneFiles
from cloudet.data.mark_planes.storage import plane_files_for_id


def load_plane_fit(
    project_dir: str | Path,
    plane_id: int,
    plane_indices: np.ndarray | None = None,
    files: PlaneFiles | None = None,
) -> dict | None:
    """Restore planes, circles, and their inliers from a saved plane.

    Reuse ``files`` when already read. A damaged entity makes the plane unreadable.
    """
    files = files if files is not None else plane_files_for_id(project_dir, plane_id)
    if files is None:
        return None
    fit = files.doc.get("fit")
    if not isinstance(fit, dict):
        return None

    def _stored(kind: str, index: int | None) -> np.ndarray | None:
        path = files.inliers.get((kind, index))
        return None if path is None else vertex_row_indices(np.load(path, allow_pickle=False), label=path.name)

    local_of = None if plane_indices is None else _plane_index_lookup(plane_indices)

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

    plane = None
    if fit.get("plane") is not None:
        plane = dict(fit["plane"])
        _attach_inliers(plane, _stored("plane", None))

    circles: list[dict] = []
    for c in fit.get("circles") or []:
        cir = circle_from_json(c)  # raises instead of dropping the circle
        entry = dict(c)
        entry.update(circle_to_json(cir))
        ci = int(entry.get("circle_index", 0))
        _attach_inliers(entry, _stored("cir", ci))
        circles.append(entry)

    if plane is None and not circles:
        return None
    out: dict = {"plane": plane}
    if circles:
        out["circles"] = circles
    return out


def _plane_index_lookup(plane_indices):
    """Build a lazy lookup of source indices in a plane, using the last repeated row."""
    indices = np.asarray(plane_indices, dtype=np.int64)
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
