"""Write group records and their point attachments."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import cloudet
from cloudet.core.picking import PickParams
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.schema import (
    circle_from_json,
    circle_to_json,
    cylinder_from_json,
    cylinder_to_json,
    plane_from_json,
    plane_to_json,
)
from cloudet.data.group_files import GroupFiles, GroupWriter, scan_group_files


def jsonable_fit_summary(fit_summary: dict | None) -> dict | None:
    """Drop GUI-only numpy caches; keep plane/cylinder/circle equations."""
    if not fit_summary:
        return fit_summary
    out: dict = {}

    planes = fit_summary.get("planes")
    if isinstance(planes, list):
        keep = (
            "plane_index",
            "normal",
            "d",
            "abcd",  # accepted on input; rewritten below
            "n_points",
            "status",
            "reasons",
            "bimodal",
            "mad_sigma_mm",
            "threshold_mm",
            "source_plane_index",
            "n_selected",
            "name",
            "inlier_indices_file",
            "inlier_n",
            "feature_side",  # no longer read (detection tries both sides); kept as saved
        )
        out_planes = []
        for p in planes:
            if not isinstance(p, dict):
                continue
            entry = {k: p[k] for k in keep if k in p}
            try:
                plane = plane_from_json(entry)
            except (KeyError, TypeError, ValueError):
                continue
            entry.update(plane_to_json(plane))
            entry.pop("abcd", None)
            out_planes.append(entry)
        out["planes"] = out_planes

    cyl_keep = (
        "cylinder_index",
        "point",
        "direction",
        "diameter_mm",
        "diameter_fixed",
        "n_points",
        "status",
        "reasons",
        "mad_sigma_mm",
        "threshold_mm",
        "name",
        "inlier_indices_file",
        "inlier_n",
    )
    cylinders = fit_summary.get("cylinders")
    if isinstance(cylinders, list):
        out_cyl = []
        for c in cylinders:
            if not isinstance(c, dict):
                continue
            entry = {k: c[k] for k in cyl_keep if k in c}
            try:
                cyl = cylinder_from_json(entry)
            except (KeyError, TypeError, ValueError):
                continue
            entry.update(cylinder_to_json(cyl))
            out_cyl.append(entry)
        out["cylinders"] = out_cyl

    cir_keep = (
        "circle_index",
        "center",
        "normal",
        "diameter_mm",
        "diameter_fixed",
        "n_points",
        "status",
        "reasons",
        "mad_sigma_mm",
        "threshold_mm",
        "name",
        "name_auto",
        "support_plane_index",
        "n_selected",
        "inlier_indices_file",
        "inlier_n",
        "center_sigma_mm",
        "normal_offset_mm",
        "feature_normal",
        "feature_quality",
        "feature_params",
        "dot",  # marker point record: local face + silver-dot height (core.circle.marker_dot)
        "rim_check",  # rim fits: scan lines and an independent centre (stickers.rim_check)
        "rim_refit",  # Detect's circles: the rim fit started at its centre (moved, or why it failed)
        "rim_finish",  # rim fits made before the finish: how far it moved them (or why it failed)
    )
    circles = fit_summary.get("circles")
    if isinstance(circles, list):
        out_cir = []
        for c in circles:
            if not isinstance(c, dict):
                continue
            entry = {k: c[k] for k in cir_keep if k in c}
            try:
                cir = circle_from_json(entry)
            except (KeyError, TypeError, ValueError):
                continue
            entry.update(circle_to_json(cir))
            out_cir.append(entry)
        out["circles"] = out_cir

    # Pass through legacy / non-primitive fit payloads unchanged.
    if not out:
        return fit_summary
    return out


def stage_group(
    writer: GroupWriter,
    group_id: int,
    name: str,
    points: np.ndarray,
    indices: np.ndarray | None,
    coarse_plane: np.ndarray | None,
    clicked: np.ndarray | None,
    color: np.ndarray | None = None,
    detection: PickParams | None = None,
    fit_summary: dict | None = None,
) -> None:
    """Write one group's files through ``writer`` (its generation), the json last as
    ``.json.tmp``: :func:`cloudet.data.group_files.commit_groups` commits it.

    When ``fit_summary`` planes / cylinders / circles carry ``inlier_local``
    (indices into ``indices``) or ``inlier_source`` (indices into the source
    cloud), each entity's inliers are written too. File names are the
    writer's; names in ``fit_summary`` are not looked at.
    """
    if int(group_id) != writer.gid:
        raise ValueError(f"group {group_id} written through the writer of group {writer.gid}")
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
        "group_id": int(group_id),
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


def group_files_for_id(project_dir: str | Path, group_id: int) -> GroupFiles | None:
    """The readable group ``group_id`` of ``project_dir`` (None: no such group; raises when unreadable)."""
    groups, bad = scan_group_files(Path(project_dir))
    for g in groups:
        if g.gid == int(group_id):
            return g
    if int(group_id) in bad:
        raise ValueError(bad[int(group_id)])
    return None


def load_group_indices(project_dir: str | Path, group_id: int, files: GroupFiles | None = None) -> np.ndarray | None:
    """The group's indices into the source cloud (None: written without them).
    ``files``: the group as already read (its json is not read again)."""
    files = files if files is not None else group_files_for_id(project_dir, group_id)
    if files is None or files.indices is None:
        return None
    return np.load(files.indices)  # plain int64 npy, no pickle


def _load_inliers(project_dir, group_id: int, kind: str, index: int) -> np.ndarray | None:
    files = group_files_for_id(project_dir, group_id)
    path = None if files is None else files.inliers.get((kind, int(index)))
    return None if path is None else np.load(path)


def _source_inliers_from_entry(
    src: dict,
    group_indices: np.ndarray | None,
    *,
    label: str,
) -> np.ndarray | None:
    """Resolve source-cloud inlier indices from ``inlier_source`` / ``inlier_local``."""
    source = src.get("inlier_source")
    local = src.get("inlier_local")
    if source is not None:
        return np.asarray(source, dtype=np.int64)
    if local is not None and group_indices is not None:
        gidx = np.asarray(group_indices, dtype=np.int64)
        loc = np.asarray(local, dtype=np.int64)
        if loc.size and (loc.min() < 0 or loc.max() >= len(gidx)):
            raise ValueError(f"{label}: inlier_local out of range for group indices")
        return gidx[loc]
    return None


_ENTITY_KINDS = (("planes", "p", "plane_index"), ("cylinders", "cyl", "cylinder_index"),
                 ("circles", "cir", "circle_index"))


def _write_fit_inlier_files(writer: GroupWriter, group_indices: np.ndarray | None,
                            fit_summary: dict | None) -> dict | None:
    """Write each entity's inliers through ``writer``; return the JSON-safe fit naming them
    (``inlier_indices_file`` null for an entity without inliers)."""
    summary = jsonable_fit_summary(fit_summary)
    if not summary or not isinstance(summary, dict):
        return summary
    gidx = None if group_indices is None else np.asarray(group_indices, dtype=np.int64)
    raw = fit_summary or {}
    for kind, tok, index_key in _ENTITY_KINDS:
        entries = summary.get(kind)
        if not isinstance(entries, list):
            continue
        src_entries = list(raw.get(kind) or [])
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            idx_i = int(entry.get(index_key, i))
            src = src_entries[i] if i < len(src_entries) and isinstance(src_entries[i], dict) else {}
            idx = _source_inliers_from_entry(src, gidx, label=f"group {writer.gid} {tok}{idx_i}")
            entry.pop("inlier_n", None)
            if idx is None:
                entry["inlier_indices_file"] = None
                continue
            path = writer.create(tok, idx_i)
            with open(path, "wb") as f:
                np.save(f, idx)
            writer.done(path)
            entry["inlier_indices_file"] = path.name
            entry["inlier_n"] = int(len(idx))
            if "n_points" not in entry:
                entry["n_points"] = int(len(idx))
    return summary
