"""Check the original vertices of an inspection when its preceding actions change."""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from cloudet.data.face_acquisition import FaceAcquisition, load_face_acquisition
from cloudet.data.face_decision_records import decision_attachments
from cloudet.data.files import capture_reads, json_digest
from cloudet.data.object_face_records import source_from_record, source_to_record
from cloudet.data.object_faces import Source
from cloudet.data.operations.catalogue_inspection import EXCLUDE_REGION, SCOPE
from cloudet.data.operations.catalogue_records import objects_from_payload
from cloudet.data.operations.catalogue_scan_moves import MOVE_MEASURED_POINTS, require_moved_mark_planes
from cloudet.data.operations.catalogue_splits import REGION_SPLIT
from cloudet.data.operations.find_history import is_find_action, timeline_find_key
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions
from cloudet.data.operations.operation_history import OperationHistory
from cloudet.data.operations.operation_replay import OperationUnavailable
from cloudet.data.survey.face_scope import contains_recorded_vertices, face_vertex_regions, restricted_face
from cloudet.data.survey.point_claims import FacePointClaims, merge_found_face_sources
from cloudet.data.survey.source_vertices import FaceSourceUnavailable, recorded_source_vertices


@dataclass(frozen=True)
class InspectionEvidence:
    """The acquisition applicable immediately before an edited inspection."""

    adjustment: str | None
    result_key: str | None
    acquisition: FaceAcquisition | None


@dataclass(frozen=True)
class InspectionMarkSupport:
    """The saved Mark vertices that overlap a selection, keyed by source identity."""

    records: dict
    regions: dict


def _mark_source_identity(source):
    return json_digest(source_to_record(source))


def capture_inspection_mark_support(root, objects, owned, selected):
    """Retain the original Mark vertices that could supply the selected rows."""
    rows = {source.scan: source.region for source in selected}
    manual = [source for _, face in objects.faces() for source in face.sources]
    support, regions = {}, {}
    with capture_reads() as records:
        for source in (*manual, *owned.sources):
            if source.mark_key is None or source.scan not in rows:
                continue
            identity = _mark_source_identity(source)
            if identity in support:
                continue
            try:
                matching = np.intersect1d(rows[source.scan], recorded_source_vertices(root, source, records))
            except (FaceSourceUnavailable, OSError):
                continue
            support[identity] = (source_to_record(Source("pick", source.scan, region=matching), regions)
                                 if len(matching) else None)
    return InspectionMarkSupport(support, regions)


_UNCHANGED_REGIONS = {"catalogue.rename_object", "catalogue.rename_face", "catalogue.assume_face_error", "catalogue.move_face"}


def _depends_on_vertices(operation):
    return operation.kind in (SCOPE, EXCLUDE_REGION) or (
        operation.kind in (MOVE_MEASURED_POINTS, REGION_SPLIT) and "selected_vertices" in operation.values
    )


_INPUT_VERSION = "preceding_point_steps"


def _changes_point_steps(operation):
    return ((operation.kind.startswith("catalogue.") and operation.kind not in _UNCHANGED_REGIONS)
            or is_find_action(operation) or "catalogue" in operation.values or "catalogue_changes" in operation.values)


def _point_step_version(version, operation):
    if not _changes_point_steps(operation):
        return version
    values = {key: value for key, value in operation.values.items() if key != _INPUT_VERSION}
    return json_digest((version, operation.identity, operation.kind, operation.targets, values,
                        operation.creates, operation.suppressed))


def point_steps_version(history):
    """Identify the preceding steps that set a face's point ownership."""
    version = ""
    omitted = deleted_actions(history)
    for operation in effective_actions(history).values():
        if operation.identity not in omitted:
            version = _point_step_version(version, operation)
    return version


def record_inspection_point_steps(history, operation):
    """Bind a selected region to the point-owning steps the operator saw."""
    if needs_inspection_point_version(operation):
        return _with_point_step_version(operation, point_steps_version(history))
    return operation


def needs_inspection_point_version(operation):
    """Recognize a point-dependent action without its saved ownership evidence."""
    return _depends_on_vertices(operation) and _INPUT_VERSION not in operation.values


def _with_point_step_version(operation, version):
    return replace(operation, values={**operation.values, _INPUT_VERSION: version})


def bind_unversioned_inspections(history):
    """Keep the point ownership that earlier inspections read before a timeline edit."""
    if not any(needs_inspection_point_version(operation) for operation in history.operations):
        return history
    version = ""
    operations = []
    for operation in history.operations:
        if needs_inspection_point_version(operation):
            operation = _with_point_step_version(operation, version)
        operations.append(operation)
        version = _point_step_version(version, operation)
    return OperationHistory(tuple(operations))


def inspection_replay_evidence(history, acquisitions):
    """Identify inspections whose earlier ownership or Find may have changed."""
    effective = effective_actions(history)
    deleted = deleted_actions(history)
    changed = False
    version = ""
    evidence = {}
    for operation in history.operations:
        surviving = effective.get(operation.identity)
        if surviving is not None and surviving.identity not in deleted:
            recorded = surviving.values.get(_INPUT_VERSION)
            if _depends_on_vertices(surviving) and (changed if recorded is None else recorded != version):
                adjustment = surviving.values.get("adjustment")
                prefix = history.timeline_prefix(operation.identity, include_selected=False)
                key = None if adjustment is None else timeline_find_key(prefix, adjustment)
                evidence[operation.identity] = InspectionEvidence(adjustment, key, acquisitions.get((adjustment, key)))
            version = _point_step_version(version, surviving)
        if _changes_point_steps(operation):
            changed |= operation != surviving
    return evidence


def _inspection_vertices(operation):
    if operation.kind == MOVE_MEASURED_POINTS:
        return operation.values["source_face"], {"scope": operation.values["selected_vertices"]}
    if operation.kind == REGION_SPLIT:
        sibling = operation.creates[0].removeprefix("face:")
        receipt = operation.values["receipt"]
        photo = receipt["after"]["records"][sibling]["photo"]
        return receipt["target"], {"scope": operation.values["selected_vertices"], "scope_photo": photo}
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


def _evidenced_face(root, objects, face, evidence, vertex_rows):
    found = _found_inspection_face(root, face.id, evidence)
    if found is None or not found.sources:
        return face
    faces = [candidate for _, candidate in objects.faces()]
    marks = {source.mark_key: vertex_rows(root, source, None) for candidate in faces for source in candidate.sources
             if source.mark_key is not None and source.region is None}
    claims = FacePointClaims()
    for candidate in faces:
        claims.add_sources(candidate.id, candidate.sources, marks)
    assigned = {source.mark_key for candidate in faces for source in candidate.sources if source.mark_key is not None}
    return merge_found_face_sources(face, found, assigned, claims)


def _archived_vertices(root, source, records, *, marks):
    if source.region is not None:
        return source.region
    if source.mark_key is not None:
        return marks.get(_mark_source_identity(source), np.empty(0, dtype=np.int64))
    return recorded_source_vertices(root, source, records)


def _require_same_partition_input(root, face, recorded, base, regions, vertex_rows):
    original = {row["scan"]: source_from_record(row, base, face.name, regions).region for row in recorded}
    current = {source.scan: source.region for source in face_vertex_regions(root, face, vertices=vertex_rows)}
    if original.keys() != current.keys() or any(not np.array_equal(rows, current[scan]) for scan, rows in original.items()):
        raise OperationUnavailable(f"{face.name} has different scan points from the recorded split.")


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
    support = operation.values.get("mark_support")
    marks = {key: source_from_record(source, base, face.name, regions).region
             for key, source in (support or {}).items() if source is not None}
    vertex_rows = partial(_archived_vertices, marks=marks)
    try:
        owned = _evidenced_face(root, objects, face, evidence, vertex_rows)
        requested_scans = {source.scan for source in selected}
        # A historical scope without a receipt cannot prove the rows of an unclipped Mark plane.
        if support is None and any(source.mark_key is not None and source.region is None
                                   and source.scan in requested_scans for source in owned.sources):
            return
        available = restricted_face(root, owned, vertices=vertex_rows)
        if operation.kind == MOVE_MEASURED_POINTS:
            require_moved_mark_planes(available, operation.values)
        if operation.kind == REGION_SPLIT:
            _require_same_partition_input(root, owned, operation.values["owned_vertices"], base, regions, vertex_rows)
        owns_vertices = contains_recorded_vertices(root, available, selected, vertices=vertex_rows)
    except OSError as error:
        raise OperationUnavailable("Saved points are unavailable for this region.") from error
    if not owns_vertices or not photos <= set(available.photo) - set(available.excluded_photo):
        raise OperationUnavailable(f"{face.name} does not contain the points recorded by this operation.")
