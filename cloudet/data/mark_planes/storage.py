"""Write plane records and their point attachments."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import cloudet
from cloudet.core.picking import PickParams
from cloudet.core.plyio import vertex_row_indices, write_ply_xyz
from cloudet.data.mark_planes.fit_records import fit_entries, fit_summary_record, source_inlier_rows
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
    if indices is not None:
        indices = vertex_row_indices(indices, label=f"plane {plane_id}")
        if len(indices) != len(points):
            raise ValueError(f"plane {plane_id} has {len(indices)} vertex numbers for {len(points)} points")
    ply = writer.create("ply")
    write_ply_xyz(ply, points)
    writer.done(ply)

    indices_name = None
    if indices is not None:
        path = writer.create("indices")
        with open(path, "wb") as f:
            np.save(f, indices)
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
    return vertex_row_indices(np.load(files.indices, allow_pickle=False), label=f"plane {plane_id}")


def _write_fit_inlier_files(writer, plane_indices, fits):
    summary = fit_summary_record(fits)
    for entry, original, role, index in fit_entries(summary, fits):
        _write_inliers(writer, plane_indices, entry, original, role, index)
    return summary


def _write_inliers(writer, plane_indices, entry, original, role, index=None):
    inliers = source_inlier_rows(original, plane_indices, label=f"plane {writer.plane_id} {role}")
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
