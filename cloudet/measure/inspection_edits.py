"""Persist manual inspection choices without overwriting acquired results."""

from dataclasses import dataclass, replace
from enum import Enum, auto

from cloudet.data.face_decisions import FaceApproval
from cloudet.data.files import project_writer
from cloudet.data.object_faces import Face
from cloudet.data.object_face_records import saved_face_decision_values
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.catalogue_inspection import record_inspection_decision
from cloudet.data.operations.catalogue_scan_moves import record_measured_point_move
from cloudet.data.operations.catalogue_splits import record_region_split
from cloudet.data.operations.inspection_evidence import capture_inspection_mark_support
from cloudet.measure.face_inputs import measured_faces, owned_faces
from cloudet.measure.face_point_rows import select_point_rows
from cloudet.data.survey.face_partition import partition_face
from cloudet.data.survey.face_scope import face_point_digest, face_vertex_regions, restricted_face
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.measure_survey import measure_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement


class InspectionChange(Enum):
    """The part of the face record changed by one deliberate operation."""

    APPROVAL = auto()
    FIT_SCOPE = auto()
    SCAN_EXCLUSION = auto()
    MARK_EXCLUSION = auto()
    REGION_EXCLUSION = auto()
    SPLIT = auto()


@dataclass(frozen=True)
class InspectionEdit:
    """The revised catalogue and the saved inspection action."""

    objects: object
    kind: InspectionChange
    face_to_select: str | None = None
    operation_id: str | None = None

    @property
    def requires_fit(self):
        """A face approval changes review status without changing any fit input."""
        return self.kind is not InspectionChange.APPROVAL


def _save_inspection_choice(root, identity, change, *, expected_version, kind, mark_support=None):
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        face = objects.face(identity)
        previous = face.decisions
        revised = change(previous)
        if saved_face_decision_values(revised) == saved_face_decision_values(previous):
            return InspectionEdit(objects, kind)
        support = None if mark_support is None else mark_support.records
        action = record_inspection_decision(face, kind.name.lower(), revised, mark_support=support)
        face.decisions = revised
        save_objects(root, objects, action=action, additional_regions=None if mark_support is None else mark_support.regions)
        return InspectionEdit(objects, kind, operation_id=action.identity)


def exclude_scan(root, identity, scan, reason, *, expected_version):
    """Record why this scan's contribution to the face is left out."""
    def change(previous):
        return replace(previous, excluded_scans={**previous.excluded_scans, scan: reason}, approved=None)
    return _save_inspection_choice(root, identity, change, expected_version=expected_version,
                                   kind=InspectionChange.SCAN_EXCLUSION)


def exclude_mark(root, identity, mark, *, expected_version):
    """Leave out an individual Mark plane even if it is found again automatically."""
    def change(previous):
        keys = tuple(dict.fromkeys((*previous.excluded_marks, mark)))
        return replace(previous, excluded_marks=keys, approved=None)
    return _save_inspection_choice(root, identity, change, expected_version=expected_version,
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
        return _save_inspection_choice(root, identity, lambda old: replace(old, approved=approval),
                                       expected_version=expected_version, kind=InspectionChange.APPROVAL)


def fit_in_region(root, identity, record, contains, *, expected_version):
    """Replace the fit's scope with the selected original point numbers."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        selected, support = _select_inspection_region(root, objects, identity, record, contains)
        if not selected.sources:
            raise InvalidMeasurement("No scan points in the region. Draw a region over the scan points.")
        face = objects.face(identity)
        revised = replace(face.decisions, scope=selected.sources, scope_photo=selected.photogrammetry, approved=None)
        face.decisions = revised
        _require_region_measurement(root, objects, record, identity)
        return _save_inspection_choice(
            root, identity, lambda _previous: revised,
            expected_version=expected_version, kind=InspectionChange.FIT_SCOPE, mark_support=support,
        )


def _require_region_measurement(root, objects, record, identity):
    """Check the proposed scope with Measure before saving the inspection choice."""
    measurement = measure_survey(root, solution=record.solution, catalogue=objects, only=identity)
    face, = measurement.faces
    if face.value is None:
        details = ". ".join(warning.rstrip(".") for warning in face.warnings)
        message = "The existing fit was kept. Measure could not fit this region."
        raise InvalidMeasurement(f"{message} {details}" if details else message)
    measurement.reads.require_current()
    _require_current_survey(root, record)


def exclude_part(root, identity, record, contains, reason, *, expected_version):
    """Reject a part of the face without reassigning its original vertices."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        selected, support = _select_inspection_region(root, objects, identity, record, contains)
        if not selected.sources:
            raise InvalidMeasurement("No scan points in the chosen part.")
        return _save_inspection_choice(
            root, identity,
            lambda old: replace(old, excluded_regions=(*old.excluded_regions,
                                                       *((source, reason) for source in selected.sources)), approved=None),
            expected_version=expected_version, kind=InspectionChange.REGION_EXCLUSION, mark_support=support,
        )


def _inspection_ownership(root, objects, identity, record):
    _require_current_survey(root, record)
    _, owned = next(iter(owned_faces(root, record.solution.identity, objects, only=identity)))
    return owned


def _select_inspection_region(root, objects, identity, record, contains):
    owned = _inspection_ownership(root, objects, identity, record)
    effective = restricted_face(root, owned)
    selected = select_point_rows(root, record, effective, contains)
    support = capture_inspection_mark_support(root, objects, owned, selected.sources)
    return selected, support


def separate_face(root, identity, record, contains, *, expected_version):
    """Move the chosen vertices into a named sibling face in one write."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        owned = _inspection_ownership(root, objects, identity, record)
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
        sibling = Face(objects.allocate_face_id(), title, direction=current.direction,
                       photo=selected.photogrammetry, sources=list(selected.sources),
                       made={"by": "split", "of": identity})
        action, regions = prepare_region_split(root, objects, owned, sibling)
        save_objects(root, objects, action=action, additional_regions=regions)
        return InspectionEdit(objects, InspectionChange.SPLIT, face_to_select=sibling.id, operation_id=action.identity)


def prepare_region_split(root, objects, owned, sibling):
    """Prepare a split from confirmed scan vertices and the retained source ownership."""
    current = objects.face(owned.id)
    vertices = face_vertex_regions(root, owned)
    support = capture_inspection_mark_support(root, objects, owned, vertices)
    parts = partition_face(root, current, owned, sibling)
    return record_region_split(objects, owned.id, parts, vertices, support)


def move_measured_face_points(root, identity, destination, record, *, expected_version):
    """Move the points used for a face, keeping the original scan vertices."""
    if identity == destination:
        raise InvalidMeasurement("Choose a different face.")
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version)
        owned = _inspection_ownership(root, objects, identity, record)
        effective = restricted_face(root, owned)
        if not effective.sources:
            raise InvalidMeasurement("This face has no scan points to move.")
        origin, target = objects.face(identity), objects.face(destination)
        selected = face_vertex_regions(root, effective)
        support = capture_inspection_mark_support(root, objects, owned, selected)
        action, regions = record_measured_point_move(origin, target, effective.sources, selected, support)
        save_objects(root, objects, action=action, additional_regions=regions)
        return objects
