"""Combine an adjustment's found regions with the faces edited by the operator."""

from dataclasses import replace

import numpy as np

from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition
from cloudet.data.object_faces import Source
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.measure.face_point_claims import FacePointClaims
from cloudet.measure.face_scope import restricted_face
from cloudet.measure.measurement_errors import InvalidMeasurement


def measured_faces(root, solution, objects, *, only=None, snapshot=None, on_issue=None):
    """Resolve each face's fit selections, reporting failures to the survey when requested."""
    pairs = []
    for owner, face in owned_faces(root, solution, objects, only=only, snapshot=snapshot, on_issue=on_issue):
        try:
            face = restricted_face(root, face)
        except (OSError, InvalidMeasurement) as error:
            if on_issue is None:
                raise
            on_issue(face.id, str(error), unavailable=True)
        pairs.append((owner, face))
    return pairs


def owned_faces(root, solution, objects, *, only=None, snapshot=None, on_issue=None):
    """Resolve acquired and assigned sources before any limits on fitting."""
    all_faces = objects.faces()
    pairs = all_faces if only is None else [(owner, face) for owner, face in all_faces if face.id == only]
    if not face_acquisition_path(root, solution).is_file():
        # Capture absence too, so a later acquisition makes this result stale.
        load_face_acquisition(root, solution)
        acquisition = None
    else:
        pose = snapshot if snapshot is not None else read_project_pose_snapshot(root)
        inputs = AcquisitionInputs.read(root, pose, objects)
        cloud_version = inputs.scans.cloud_content_version(root)
        versions = inputs.acquisition_versions(objects, cloud_version, pairs=pairs)
        acquisition = load_face_acquisition(root, solution, only=only, versions=versions)
    if acquisition is None:
        return pairs
    manual_marks = {source.mark_key for _, face in all_faces for source in face.sources if source.kind == "mark"}
    mark_rows = inputs.mark_vertex_rows(manual_marks)
    claims = FacePointClaims()
    for _, face in all_faces:
        claims.add_sources(face.id, face.sources, mark_rows)
    resolved = []
    for owner, face in pairs:
        found = acquisition.faces.get(face.id)
        if found is not None and found.stale and on_issue is not None:
            reason = found.reason.rstrip(".")
            on_issue(face.id, f"Find again to use the scan sources ({reason}).", unavailable=False)
        resolved.append((owner, _with_found_sources(face, found, manual_marks, claims)))
    return resolved


def _with_found_sources(face, result, manual_marks, claims):
    if result is None or not result.sources:
        return face
    sources = list(face.sources)
    marked = {source.scan for source in sources if source.kind == "mark"}
    picked = {source.scan: index for index, source in enumerate(sources) if source.kind == "pick"}
    found_marks = {source.scan for source in result.sources
                   if source.kind == "mark" and source.mark_key not in manual_marks}
    for source in result.sources:
        scan = source.scan
        if source.kind == "mark":
            if source.mark_key not in manual_marks and scan not in picked:
                sources.append(source)
        elif scan not in marked and scan not in found_marks:
            available = claims.available(face.id, scan, source.region)
            if not len(available):
                continue
            if scan not in picked:
                sources.append(replace(source, region=available))
            else:
                index = picked[scan]
                manual = sources[index]
                if manual.region is not None:
                    joined = np.union1d(manual.region, available)
                    sources[index] = Source("pick", scan, region=joined, refs=manual.refs)
    return replace(face, sources=sources)
