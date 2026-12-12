"""Write plane records and their point attachments."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import cloudet
from cloudet.core.picking import PickParams
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.mark_planes.fit_records import fit_summary_record
from cloudet.data.mark_planes.files import PlaneFiles, PlaneWriter, scan_plane_files


def stage_plane(
    writer: PlaneWriter,
    plane_id: int,
    name: str,
    points: np.ndarray,
    indices: np.ndarray | None,
    coarse_plane: np.ndarray | None,
    clicked: np.ndarray | None,
    color: np.ndarray | None = None,
    detection: PickParams | None = None,
    fit_summary: dict | None = None,
) -> None:
    """Write one plane's files through ``writer`` (its generation), the json last as
    ``.json.tmp``: :func:`cloudet.data.mark_planes.files.commit_planes` commits it.

    When ``fit_summary`` planes and circles carry ``inlier_local``
    (indices into ``indices``) or ``inlier_source`` (indices into the source
    cloud), each entity's inliers are written too. File names are the
    writer's; names in ``fit_summary`` are not looked at.
    """
    if int(plane_id) != writer.plane_id:
        raise ValueError(f"plane {plane_id} written through the writer of plane {writer.plane_id}")
    ply = writer.create("ply")
    write_ply_xyz(ply, points)
    writer.done(ply)

    indices_name = None
    if indices is not None:
        path = writer.create("indices")
        with open(path, "wb") as f:
            np.save(f, np.asarray(indices, dtype=np.int64))
        writer.done(path)
        indices_name = path.name

    writer.write_json({
        "version": 1,
        "units": "mm",
        "plane_id": int(plane_id),
        "name": str(name),
        "num_points": int(len(points)),
        "ply_file": ply.name,
        "indices_file": indices_name,
        "coarse_plane": None if coarse_plane is None else np.asarray(coarse_plane).tolist(),
        "clicked": None if clicked is None else np.asarray(clicked).tolist(),
        "color": None if color is None else np.asarray(color).tolist(),
        "detection": None if detection is None else asdict(detection),
        "fit": _write_fit_inlier_files(writer, indices, fit_summary),
        "software": {"cloudet": cloudet.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })


def plane_files_for_id(project_dir: str | Path, plane_id: int) -> PlaneFiles | None:
    """The readable plane ``plane_id`` of ``project_dir`` (None: no such plane; raises when unreadable)."""
    planes, bad = scan_plane_files(Path(project_dir))
    for g in planes:
        if g.plane_id == int(plane_id):
            return g
    if int(plane_id) in bad:
        raise ValueError(bad[int(plane_id)])
    return None


def load_plane_indices(project_dir: str | Path, plane_id: int, files: PlaneFiles | None = None) -> np.ndarray | None:
    """The plane's indices into the source cloud (None: written without them).
    ``files``: the plane as already read (its json is not read again)."""
    files = files if files is not None else plane_files_for_id(project_dir, plane_id)
    if files is None or files.indices is None:
        return None
    return np.load(files.indices)  # plain int64 npy, no pickle


def _source_inliers_from_entry(
    src: dict,
    plane_indices: np.ndarray | None,
    *,
    label: str,
) -> np.ndarray | None:
    """Resolve source-cloud inlier indices from ``inlier_source`` / ``inlier_local``."""
    source = src.get("inlier_source")
    local = src.get("inlier_local")
    if source is not None:
        return np.asarray(source, dtype=np.int64)
    if local is not None and plane_indices is not None:
        gidx = np.asarray(plane_indices, dtype=np.int64)
        loc = np.asarray(local, dtype=np.int64)
        if loc.size and (loc.min() < 0 or loc.max() >= len(gidx)):
            raise ValueError(f"{label}: inlier_local out of range for plane indices")
        return gidx[loc]
    return None


def _write_fit_inlier_files(writer, plane_indices, fits):
    summary = fit_summary_record(fits)
    if not summary:
        return summary
    if summary.get("plane") is not None:
        _write_inliers(writer, plane_indices, summary["plane"], fits["plane"], "plane")
    original_circles = {int(row.get("circle_index", index)): row
                        for index, row in enumerate(fits.get("circles") or ())}
    for fallback, circle in enumerate(summary.get("circles") or ()):
        index = int(circle.get("circle_index", fallback))
        _write_inliers(writer, plane_indices, circle, original_circles[index], "cir", index)
    return summary


def _write_inliers(writer, plane_indices, entry, original, role, index=None):
    inliers = _source_inliers_from_entry(original, plane_indices, label=f"plane {writer.plane_id} {role}")
    entry.pop("inlier_n", None)
    entry["inlier_indices_file"] = None
    if inliers is not None:
        path = writer.create(role, index)
        with path.open("wb") as stream:
            np.save(stream, inliers)
        writer.done(path)
        entry["inlier_indices_file"] = path.name
        entry["inlier_n"] = int(len(inliers))
        entry.setdefault("n_points", int(len(inliers)))
