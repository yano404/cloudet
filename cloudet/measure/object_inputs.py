"""Resolve the objects document's face IDs into inputs for reduction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import warnings

from cloudet.data.files import file_digest_if_readable as source_digest
from cloudet.data.files import capture_reads, content_digest
from cloudet.core.plane import fit_plane_lsq
from cloudet.core.plyio import read_ply_xyz, read_ply_xyz_rows
from cloudet.data.objects import load_objects, objects_path
from cloudet.data.group_files import scan_group_files
from cloudet.data.store import load_settings
from cloudet.measure.multiscan import FaceObservation, prepare_multiscan_inputs
from cloudet.measure.saved_faces import entry_face_plane, scan_groups_dir
from cloudet.data.scans import scan_cloud_path


def _mark_observation(root, source, cache):
    if source.scan not in cache:
        with capture_reads() as records:
            groups, _ = scan_group_files(scan_groups_dir(root, source.scan, "register").parent)
        cache[source.scan] = {group.gid: (group, content_digest(records[group.source.resolve()])) for group in groups}
    group, fingerprint = cache[source.scan].get(source.group_id, (None, None))
    if group is None or group.ply is None or group.indices is None:
        raise ValueError(f"{source.scan}: no saved group {source.group_id} with points and indices")
    if source.fingerprint and source.fingerprint != fingerprint:
        warnings.warn(f"Mark face {source.scan}/{source.group_id}/{source.plane_index} changed after assignment.",
                      stacklevel=2)
        return None
    fits = (group.doc.get("fit") or {}).get("planes") or []
    entry = next((p for i, p in enumerate(fits) if int(p.get("plane_index", i)) == source.plane_index), None)
    indices = group.inliers.get(("planes", source.plane_index))
    if entry is None or indices is None:
        raise ValueError(f"{source.scan}: group {source.group_id} has no inliers for plane {source.plane_index}")
    label = str(group.doc.get("name", f"G{source.group_id}"))
    vertex_indices = np.load(group.indices)
    mask = np.isin(vertex_indices, np.load(indices))
    plane, points, known = entry_face_plane(source.scan, label, dict(entry, plane_index=source.plane_index), read_ply_xyz(group.ply), mask)
    if not known:
        raise ValueError(f"{source.scan}: group {source.group_id} has no inliers for plane {source.plane_index}")
    return FaceObservation(plane, points, "register"), group.source


def _pick_observation(root, face_id, source):
    if source.region is None:
        raise ValueError(f"face {face_id!r}: the pick has no vertex indices")
    points = read_ply_xyz_rows(scan_cloud_path(root, source.scan), source.region)
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError(f"face {face_id!r}: its pick in {source.scan} does not define a plane")
    fitted = fit_plane_lsq(points)
    residual = points @ fitted.normal + fitted.d
    sigma = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    entry = {"normal": fitted.normal, "d": fitted.d, "n_points": len(points), "mad_sigma_mm": sigma}
    plane, points, _ = entry_face_plane(source.scan, face_id, entry, points, None)
    return FaceObservation(plane, points, "measure")


def load_reduction_inputs(root: str | Path, recipe: dict, *, assumed_face_sigma_mm: float | None = None):
    """Bind a recipe's face IDs to its Mark fits, picked vertices, and selected photo points."""
    from cloudet.data.photogrammetry import load_photogrammetry

    root = Path(root)
    objects = load_objects(root)
    if objects is None:
        raise FileNotFoundError("project has no saved objects")
    observations, groups = {}, {}
    group_cache = {}
    with capture_reads() as photo_records:
        photo = load_photogrammetry(root)
    resolved_specs = {}
    point_inputs = {}
    for alias, spec in (recipe.get("faces") or {}).items():
        if not isinstance(spec, dict):
            raise ValueError(f"faces.{alias}: expected a face specification")
        face_id = spec.get("face_id", alias)
        face = objects.face(face_id)
        found = []
        for source in face.sources:
            if source.kind == "mark":
                resolved = _mark_observation(root, source, group_cache)
                if resolved is None:
                    continue
                record, path = resolved
                groups[record.key] = [str(path.relative_to(root)), source_digest(path)]
            else:
                cloud = scan_cloud_path(root, source.scan)
                before = source_digest(cloud)
                record = _pick_observation(root, face.id, source)
                if source_digest(cloud) != before:
                    raise ValueError(f"{source.scan}: the point cloud changed while reading the pick")
                point_inputs[f"Pick {source.scan}"] = [str(cloud), before]
            found.append(record)
        observations[alias] = found
        record = dict(spec)
        if "photogrammetry" in spec or not found:
            ph = dict(spec.get("photogrammetry") or {})
            excluded = set(ph.pop("exclude", ()))
            points = list(ph.get("points", face.photo))
            if set(points) - set(face.photo):
                raise ValueError(f"face {face.id!r}: the recipe names photo points assigned to another face")
            keep = [p for p in points if p not in excluded]
            if photo is not None:
                keep = [p for p in keep if (measured := photo.get(p)) is None or measured.use]
            ph["points"] = keep
            if not found:
                ph.setdefault("thickness_mm", 0.0)
                ph.setdefault("thickness_sigma_mm", 0.0)
            if ph["points"]:
                record["photogrammetry"] = ph
            else:
                record.pop("photogrammetry", None)
        resolved_specs[alias] = record
    if not observations:
        raise ValueError("the recipe names no object faces")

    path = objects_path(root)
    source_files = {"Objects": [str(path.relative_to(root)), source_digest(path)], **point_inputs}
    if photo is not None and any(spec.get("photogrammetry") for spec in resolved_specs.values()):
        from cloudet.data.photogrammetry import photogrammetry_path

        photo_path = photogrammetry_path(root)
        source_files["Photogrammetry"] = [str(photo_path.relative_to(root)), content_digest(photo_records[photo_path.resolve()])]
    params = load_settings(root).registration
    return prepare_multiscan_inputs(root, {**recipe, "faces": resolved_specs}, observations, phase="measure",
                                    params=params, face_sigma_mm=assumed_face_sigma_mm or 0.0,
                                    provenance={"groups": groups, "face_sources": source_files})
