"""Persist manual inspection choices without overwriting acquired results."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial

import numpy as np

from cloudet.data.face_decisions import FaceApproval, FaceDecisions, FaceExclusion
from cloudet.data.files import capture_reads, project_writer
from cloudet.data.object_faces import Face
from cloudet.data.object_face_records import saved_face_decision_values, source_to_record
from cloudet.data.object_storage import ANY_OBJECTS_VERSION, load_objects, save_objects, undo_catalogue_action
from cloudet.data.object_undo import latest_catalogue_undo
from cloudet.data.operations.catalogue_inspection import record_inspection_decision
from cloudet.data.operations.inspection_evidence import capture_inspection_mark_support
from cloudet.measure.face_inputs import measured_faces, owned_faces
from cloudet.measure.face_point_rows import select_point_rows
from cloudet.data.survey.face_scope import face_point_digest, restricted_face
from cloudet.measure.face_source_points import source_vertex_numbers
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.measurement_errors import InvalidMeasurement


class InspectionChange(Enum):
    """The part of the face record changed by one deliberate operation."""

    APPROVAL = auto()
    FIT_SCOPE = auto()
    SCAN_EXCLUSION = auto()
    MARK_EXCLUSION = auto()
    REGION_EXCLUSION = auto()
    SPLIT = auto()


def restore_inspection_choice(current, kind, previous, applied):
    """Restore this edit's fields and retain other choices made after it."""
    changes = {"approved": previous.approved} if current.approved == applied.approved else {}
    if kind is InspectionChange.APPROVAL:
        _require_same_choice(current.approved, applied.approved)
    elif kind is InspectionChange.FIT_SCOPE:
        _require_same_choice((current.scope_photo, _regions(current.scope)),
                             (applied.scope_photo, _regions(applied.scope)))
        changes.update(scope=previous.scope, scope_photo=previous.scope_photo)
    elif kind is InspectionChange.SCAN_EXCLUSION:
        changes["excluded_scans"] = _prior_scan_choices(current, previous, applied)
    elif kind is InspectionChange.MARK_EXCLUSION:
        count = len(applied.excluded_marks)
        _require_same_choice(current.excluded_marks[:count], applied.excluded_marks)
        changes["excluded_marks"] = (*previous.excluded_marks, *current.excluded_marks[count:])
    elif kind is InspectionChange.REGION_EXCLUSION:
        count = len(applied.excluded_regions)
        _require_same_choice(_exclusions(current.excluded_regions[:count]), _exclusions(applied.excluded_regions))
        changes["excluded_regions"] = (*previous.excluded_regions, *current.excluded_regions[count:])
    return replace(current, **changes)


def _require_same_choice(current, applied):
    if current != applied:
        raise InvalidMeasurement("This inspection choice changed after it was saved.")


def _regions(sources):
    return None if sources is None else tuple(map(source_to_record, sources))


def _exclusions(regions):
    return tuple((source_to_record(source), reason) for source, reason in regions)


def _prior_scan_choices(current, before, after):
    revised = dict(current.excluded_scans)
    for scan, reason in after.excluded_scans.items():
        if before.excluded_scans.get(scan) == reason:
            continue
        _require_same_choice(revised.get(scan), reason)
        if scan in before.excluded_scans:
            revised[scan] = before.excluded_scans[scan]
        else:
            del revised[scan]
    return revised


@dataclass(frozen=True)
class InspectionEdit:
    """The revised catalog and the preceding choices for one face."""

    objects: object
    previous: FaceDecisions
    kind: InspectionChange | None
    undo: Callable | None = None
    face_to_select: str | None = None
    operation_id: str | None = None

    @property
    def requires_fit(self):
        """A face approval changes review status without changing any fit input."""
        return self.kind is not InspectionChange.APPROVAL


def change_inspection(root, identity, change, *, expected_version, kind=None, mark_support=None):
    """Apply a face decision against the object's current saved version."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        face = objects.face(identity)
        previous = face.decisions
        revised = change(previous)
        if saved_face_decision_values(revised) == saved_face_decision_values(previous):
            return InspectionEdit(objects, previous, kind)
        support = None if mark_support is None else mark_support.records
        action = None if kind is None else record_inspection_decision(face, kind.name.lower(), revised, mark_support=support)
        face.decisions = revised
        save_objects(root, objects, action=action, additional_regions=None if mark_support is None else mark_support.regions)
        if kind is None:
            return InspectionEdit(objects, previous, kind)
        saved = latest_catalogue_undo(root)
        undo = partial(_restore_choice, saved.operation_id, identity, kind, (previous, face.decisions))
        return InspectionEdit(objects, previous, kind, undo, operation_id=saved.operation_id)


def _restore_choice(operation, identity, kind, decisions, root, *, expected_version=ANY_OBJECTS_VERSION):
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        face = objects.face(identity)
        current = face.decisions
        restore_inspection_choice(current, kind, *decisions)
        restored = undo_catalogue_action(root, operation)
        return InspectionEdit(restored, current, kind)


def _restore_split(operation, original, part, root, *, expected_version=ANY_OBJECTS_VERSION):
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        previous = objects.face(original).decisions
        objects.undo_split(original, expected_part=part)
        restored = undo_catalogue_action(root, operation)
        return InspectionEdit(restored, previous, InspectionChange.SPLIT, face_to_select=original)


def exclude_scan(root, identity, scan, reason, *, expected_version):
    """Record why this scan's contribution to the face is left out."""
    def change(previous):
        return replace(previous, excluded_scans={**previous.excluded_scans, scan: reason}, approved=None)
    return change_inspection(root, identity, change, expected_version=expected_version,
                             kind=InspectionChange.SCAN_EXCLUSION)


def exclude_mark(root, identity, mark, *, expected_version):
    """Leave out an individual Mark plane even if it is found again automatically."""
    def change(previous):
        keys = tuple(dict.fromkeys((*previous.excluded_marks, mark)))
        return replace(previous, excluded_marks=keys, approved=None)
    return change_inspection(root, identity, change, expected_version=expected_version,
                             kind=InspectionChange.MARK_EXCLUSION)


def _require_current_survey(root, record):
    actual = load_active_survey(root)
    if actual is None or not actual.is_current or actual != record:
        raise InvalidMeasurement("The measured inputs have changed. Select the face again.")


def apply_inspection_edit(root, record, action):
    """Check the result used by a decision in the same lock as its write."""
    with project_writer(root):
        _require_current_survey(root, record)
        return action()


def _require_fit(root, objects, identity, record):
    _require_current_survey(root, record)
    return next(face for _, face in measured_faces(root, record.solution.identity, objects, only=identity))


def accept_face(root, identity, record, *, expected_version):
    """Remember that the exact point set and adjustment were accepted."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        effective = _require_fit(root, objects, identity, record)
        approval = FaceApproval(record.solution.identity, face_point_digest(root, effective))
        return change_inspection(root, identity, lambda old: replace(old, approved=approval),
                                 expected_version=expected_version, kind=InspectionChange.APPROVAL)


def fit_in_region(root, identity, record, contains, *, expected_version):
    """Replace the fit's scope with the selected original point numbers."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        selected, support = _select_inspection_region(root, objects, identity, record, contains)
        if not selected.sources:
            raise InvalidMeasurement("No scan points in the region. Draw a region over the scan points.")
        return change_inspection(
            root, identity,
            lambda old: replace(old, scope=selected.sources, scope_photo=selected.photogrammetry, approved=None),
            expected_version=expected_version, kind=InspectionChange.FIT_SCOPE, mark_support=support,
        )


def exclude_part(root, identity, record, contains, reason, *, expected_version):
    """Reject a part of the face without reassigning its original vertices."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        selected, support = _select_inspection_region(root, objects, identity, record, contains)
        if not selected.sources:
            raise InvalidMeasurement("No scan points in the chosen part.")
        return change_inspection(
            root, identity,
            lambda old: replace(old, excluded_regions=(*old.excluded_regions,
                                                       *((source, reason) for source in selected.sources)), approved=None),
            expected_version=expected_version, kind=InspectionChange.REGION_EXCLUSION, mark_support=support,
        )


def _select_inspection_region(root, objects, identity, record, contains):
    _require_current_survey(root, record)
    _, owned = next(iter(owned_faces(root, record.solution.identity, objects, only=identity)))
    effective = restricted_face(root, owned)
    selected = select_point_rows(root, record, effective, contains)
    support = capture_inspection_mark_support(root, objects, owned, selected.sources)
    return selected, support


def separate_face(root, identity, record, contains, *, expected_version):
    """Move the chosen vertices into a named sibling face in one write."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        _require_current_survey(root, record)
        _, owned = next(iter(owned_faces(root, record.solution.identity, objects, only=identity)))
        effective = restricted_face(root, owned)
        selected = select_point_rows(root, record, effective, contains)
        remaining = select_point_rows(root, record, effective, lambda uv: ~contains(uv))
        if not selected.sources or not remaining.sources:
            raise InvalidMeasurement("Choose one part of the face and leave points in the other part.")
        current = objects.face(identity)
        owner = objects.owner(identity)
        siblings = owner.faces if owner is not None else objects.unassigned
        names = {face.name.casefold() for face in siblings}
        number = 2
        while f"{current.name} ({number})".casefold() in names:
            number += 1
        title = f"{current.name} ({number})"
        kept, moved_marks = _remaining_sources(root, owned.sources, selected.sources)
        sibling = Face(objects.allocate_face_id(), title, direction=current.direction,
                       photo=selected.photogrammetry, sources=list(selected.sources),
                       made={"by": "split", "of": identity},
                       decisions=FaceDecisions(excluded_marks=moved_marks, split_from=identity))
        retained = _retained_part(current, kept, selected.photogrammetry)
        objects.replace_with_split(identity, [retained, sibling])
        save_objects(root, objects, action="split")
        undo = latest_catalogue_undo(root)
        return InspectionEdit(objects, current.decisions, InspectionChange.SPLIT,
                              partial(_restore_split, undo.operation_id, identity, sibling.id),
                              face_to_select=sibling.id, operation_id=undo.operation_id)


def _retained_part(face, sources, moved_photo):
    retained = replace(face, photo=tuple(name for name in face.photo if name not in moved_photo), sources=[],
                       decisions=replace(face.decisions, approved=None))
    for source in sources:
        retained.append_scan_source(source)
    return retained


def _remaining_sources(root, ownership, moved):
    """Keep clipped Mark planes linked to their original exclusion and point file."""
    by_scan = {source.scan: source.region for source in moved}
    retained, split_marks = [], []
    with capture_reads() as records:
        for source in ownership:
            selected = by_scan.get(source.scan)
            if selected is None:
                retained.append(source)
                continue
            rows = source_vertex_numbers(root, source, records)
            keep = rows[~np.isin(rows, selected)]
            if len(keep) == len(rows):
                retained.append(source)
                continue
            if source.mark_key is not None:
                split_marks.append(source.mark_key)
            # Even an empty Mark assignment prevents Find from reclaiming the moved rows.
            if len(keep) or source.mark_key is not None:
                retained.append(replace(source, region=keep, attachment=None))
    return retained, tuple(split_marks)


def move_measured_face_points(root, identity, destination, record, *, expected_version):
    """Move the points used for a face, keeping the original scan vertices."""
    if identity == destination:
        raise InvalidMeasurement("Choose a different face.")
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        effective = _require_fit(root, objects, identity, record)
        if not effective.sources:
            raise InvalidMeasurement("This face has no scan points to move.")
        origin, target = objects.face(identity), objects.face(destination)
        moved_marks, removed = set(), []
        reason = FaceExclusion(f"Moved to {target.name}")
        for source in effective.sources:
            target.append_scan_source(source)
            if source.kind == "mark":
                moved_marks.add(source.mark_key)
            elif source.region is not None:
                removed.append((source, reason))
        origin.sources = [source for source in origin.sources if source.mark_key not in moved_marks]
        decisions = origin.decisions
        origin.decisions = replace(decisions, excluded_regions=(*decisions.excluded_regions, *removed),
                                   excluded_marks=tuple(dict.fromkeys((*decisions.excluded_marks, *sorted(moved_marks)))),
                                   approved=None)
        target.decisions = replace(target.decisions, approved=None)
        save_objects(root, objects, action="move_measured_points")
        return objects
