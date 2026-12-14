"""Check the original vertices of an inspection when its preceding actions change."""

from dataclasses import dataclass, replace

from cloudet.data.face_acquisition import FaceAcquisition, load_face_acquisition
from cloudet.data.face_decision_records import decision_attachments
from cloudet.data.files import capture_reads
from cloudet.data.object_face_records import source_from_record
from cloudet.data.operations.catalogue_inspection import EXCLUDE_REGION, SCOPE
from cloudet.data.operations.catalogue_records import objects_from_payload
from cloudet.data.operations.find_history import is_find_action, timeline_find_key
from cloudet.data.operations.operation_controls import effective_actions
from cloudet.data.operations.operation_replay import OperationUnavailable
from cloudet.data.survey.face_scope import contains_recorded_vertices, restricted_face
from cloudet.data.survey.point_claims import FacePointClaims, merge_found_face_sources
from cloudet.data.survey.source_vertices import FaceSourceUnavailable, recorded_source_vertices


@dataclass(frozen=True)
class InspectionEvidence:
    """The acquisition applicable immediately before an edited inspection."""

    adjustment: str | None
    result_key: str | None
    acquisition: FaceAcquisition | None


def inspection_replay_evidence(history, acquisitions):
    """Identify inspections whose earlier ownership or Find may have changed."""
    effective = effective_actions(history)
    changed = False
    evidence = {}
    for operation in history.operations:
        surviving = effective.get(operation.identity)
        if changed and surviving is not None and surviving.kind in (SCOPE, EXCLUDE_REGION):
            adjustment = surviving.values.get("adjustment")
            prefix = history.timeline_prefix(operation.identity, include_selected=False)
            key = None if adjustment is None else timeline_find_key(prefix, adjustment)
            evidence[operation.identity] = InspectionEvidence(adjustment, key, acquisitions.get((adjustment, key)))
        if operation.kind.startswith("catalogue.") or is_find_action(operation):
            changed |= operation != surviving
    return evidence


def _inspection_vertices(operation):
    if "decision" in operation.values:
        face = operation.targets[0].removeprefix("face:")
        return face, operation.values["decision"]
    changed = operation.values["faces"]
    identity, = changed["after"]
    before = changed["before"][identity]["face"].get("decisions", {})
    after = changed["after"][identity]["face"].get("decisions", {})
    if operation.kind == EXCLUDE_REGION:
        excluded = [item for item in after.get("excluded_regions", ()) if item not in before.get("excluded_regions", ())]
        return identity, {"excluded_regions": excluded}
    return identity, after


def _found_inspection_face(root, identity, evidence):
    if evidence.acquisition is not None:
        return evidence.acquisition.faces.get(identity)
    if evidence.result_key is None:
        return None
    acquisition = load_face_acquisition(root, evidence.adjustment, only=identity, result_key=evidence.result_key)
    return None if acquisition is None else acquisition.faces.get(identity)


def _evidenced_face(root, objects, face, evidence):
    found = _found_inspection_face(root, face.id, evidence)
    if found is None or not found.sources:
        return face
    faces = [candidate for _, candidate in objects.faces()]
    scans = {source.scan for source in found.sources}
    marks, unavailable = {}, set()
    with capture_reads() as records:
        for candidate in faces:
            for source in candidate.sources:
                if source.mark_key is not None and source.scan in scans:
                    try:
                        marks[source.mark_key] = recorded_source_vertices(root, source, records)
                    except (FaceSourceUnavailable, OSError):
                        unavailable.add(source.scan)
    claims = FacePointClaims()
    for candidate in faces:
        claims.add_sources(candidate.id, candidate.sources, marks)
    assigned = {source.mark_key for candidate in faces for source in candidate.sources if source.mark_key is not None}
    if unavailable:
        found = replace(found, sources=tuple(source for source in found.sources if source.scan not in unavailable))
    return merge_found_face_sources(face, found, assigned, claims)


def verify_inspection_vertices(document, operation, evidence, base, regions):
    """Skip an inspection if the selected vertices are no longer held by its face."""
    identity, selection = _inspection_vertices(operation)
    sources = tuple(decision_attachments(selection))
    photos = set(selection.get("scope_photo", ()))
    if not sources and not photos:
        return
    root = base.parent
    objects = objects_from_payload(document, base, regions=regions)
    face = objects.face(identity)
    selected = tuple(source_from_record(source, base, face.name, regions) for source in sources)
    try:
        available = restricted_face(root, _evidenced_face(root, objects, face, evidence))
        owns_vertices = contains_recorded_vertices(root, available, selected)
    except OSError as error:
        raise OperationUnavailable("Saved points are unavailable for this region.") from error
    if not owns_vertices or not photos <= set(available.photo) - set(available.excluded_photo):
        raise OperationUnavailable(f"{face.name} does not contain the points recorded by this operation.")
