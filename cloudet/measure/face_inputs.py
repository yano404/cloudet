"""Combine an adjustment's found regions with the faces edited by the operator."""

from dataclasses import dataclass, field, replace

from cloudet.data.face_acquisition import AcquisitionIndex, cached_face_acquisition_path, face_acquisition_path, load_face_acquisition
from cloudet.data.objects import Objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.survey.point_claims import FacePointClaims, merge_found_face_sources
from cloudet.measure.acquisition_inputs import AcquisitionInputs, load_current_acquisition
from cloudet.data.survey.face_scope import restricted_face
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.source_vertices import FaceSourceUnavailable


@dataclass
class FaceInputAudit:
    """Inputs consulted during fitting, including a decision to omit prior Find sources."""

    unavailable: dict = field(default_factory=dict)
    acquisition_warnings: dict = field(default_factory=dict)
    uses_find_evidence: bool = False


@dataclass(frozen=True)
class FindPreview:
    """The stored acquisition chosen for a read-only history preview."""

    index: AcquisitionIndex
    from_active: bool = False


class FindPreviewUnavailable(InvalidMeasurement):
    """The historical acquisition cannot supply the original selected points."""


@dataclass(frozen=True, eq=False)
class FitCatalogue:
    """Read faces with a chosen historical Find result, if one existed."""

    objects: Objects
    result_key: str | None
    preview_find: FindPreview | None = None


def measured_faces(root, solution, objects, *, only=None, snapshot=None, audit=None):
    """Resolve each face's fit selections, reporting failures to the survey when requested."""
    pairs = []
    for owner, face in owned_faces(root, solution, objects, only=only, snapshot=snapshot, audit=audit):
        try:
            face = restricted_face(root, face)
        except (OSError, FaceSourceUnavailable) as error:
            if audit is None:
                raise
            audit.unavailable[face.id] = str(error)
        pairs.append((owner, face))
    return pairs


def owned_faces(root, solution, objects, *, only=None, snapshot=None, audit=None):
    """Resolve acquired and assigned sources before any limits on fitting."""
    captured = objects if isinstance(objects, FitCatalogue) else None
    if captured is not None:
        objects = captured.objects
    all_faces = objects.faces()
    pairs = all_faces if only is None else [(owner, face) for owner, face in all_faces if face.id == only]
    if captured is not None and captured.result_key is None:
        return pairs
    result_key = None if captured is None else captured.result_key
    preview_find = None if captured is None else captured.preview_find
    if preview_find is None and not _has_fit_acquisition(root, solution, result_key):
        return pairs

    pose = snapshot if snapshot is not None else read_project_pose_snapshot(root)
    inputs = AcquisitionInputs.read(root, pose, objects)
    manual_marks = [source for _, face in all_faces for source in face.sources if source.kind == "mark"]
    mark_keys = {source.mark_key for source in manual_marks}
    mark_claims = inputs.mark_claims(source.mark_key for source in manual_marks if source.region is None)
    blocked = mark_claims.blocked_scans
    cloud_version = inputs.scans.cloud_content_version(root)
    versions = inputs.acquisition_versions(objects, cloud_version, pairs=pairs, unreadable_mark_scans=blocked)
    acquisition = _read_fit_acquisition(root, solution, versions, only, result_key, preview_find)
    if acquisition is None:
        return pairs
    if preview_find is not None and preview_find.from_active:
        readable_scans = inputs.scans.cloud_paths.keys() - blocked
        _require_active_preview_sources(acquisition, preview_find.index, versions, readable_scans)

    claims = FacePointClaims()
    for _, face in all_faces:
        claims.add_sources(face.id, face.sources, mark_claims.rows)
    resolved = []
    for owner, face in pairs:
        found = _available_found_sources(acquisition.faces.get(face.id), face.id, blocked, audit)
        resolved.append((owner, merge_found_face_sources(face, found, mark_keys, claims)))
    return resolved


def _has_fit_acquisition(root, solution, result_key):
    path = (face_acquisition_path(root, solution) if result_key is None else
            cached_face_acquisition_path(root, solution, result_key))
    if path.is_file():
        return True
    # Capture absence too, so a later acquisition makes this result stale.
    load_face_acquisition(root, solution, result_key=result_key)
    return False


def _read_fit_acquisition(root, solution, versions, only, result_key, preview_find):
    try:
        return load_current_acquisition(root, solution, versions, only=only, result_key=result_key,
                                        index=None if preview_find is None else preview_find.index)
    except (OSError, KeyError, TypeError, ValueError) as error:
        if preview_find is None:
            raise
        raise FindPreviewUnavailable(f"The saved Find points could not be read. {error}") from error


def _require_active_preview_sources(acquisition, index, versions, readable_scans):
    for identity in versions.faces.keys() & index.entries.keys():
        found = acquisition.faces.get(identity)
        if found is None or found.stale or any(source.scan not in readable_scans for source in found.sources):
            raise FindPreviewUnavailable("The active Find no longer verifies the points for this saved state.")


def _available_found_sources(found, face_id, blocked_scans, audit):
    if found is None:
        return None
    if audit is not None:
        audit.uses_find_evidence |= found.stale or bool(found.sources)
        if found.stale:
            reason = found.reason.rstrip(".")
            audit.acquisition_warnings[face_id] = f"Find again to use the scan sources ({reason})."
    safe_sources = tuple(source for source in found.sources if source.scan not in blocked_scans)
    if len(safe_sources) == len(found.sources):
        return found
    if audit is not None:
        names = ", ".join(sorted({source.scan for source in found.sources if source.scan in blocked_scans}))
        audit.acquisition_warnings[face_id] = f"Find sources omitted from {names}: unreadable Mark points."
    return replace(found, sources=safe_sources)
