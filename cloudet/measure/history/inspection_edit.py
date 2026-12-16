"""Verify inspection changes against the chosen face's historical evidence."""

from dataclasses import asdict, dataclass

from cloudet.data.face_decisions import FaceApproval
from cloudet.data.face_decision_records import decision_attachments
from cloudet.data.object_face_records import face_from_record, source_from_record
from cloudet.data.object_storage import objects_from_payload
from cloudet.data.operations.inspection_commands import (
    APPROVAL, INSPECTION_COMMANDS, POINT_INSPECTIONS, require_inspection_decision,
)
from cloudet.data.operations.inspection_evidence import InspectionMarkSupport, capture_inspection_mark_support
from cloudet.data.operations.catalogue_scan_moves import MOVE_MEASURED_POINTS, require_moved_mark_planes
from cloudet.data.pose_files import active_adjustment_id, read_project_pose_snapshot
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import load_scans
from cloudet.measure.acquisition_scans import AcquisitionScans
from cloudet.measure.face_inputs import FaceInputAudit, FitCatalogue, owned_faces
from cloudet.data.survey.face_scope import contains_recorded_vertices, face_point_digest, face_vertex_regions, restricted_face
from cloudet.measure.inspection_edits import prepare_region_split
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_solution import resolve_survey_solution
from cloudet.data.operations.find_history import timeline_find_key
from cloudet.measure.history.rows import preview_measure_action
from cloudet.measure.history.placements import timeline_adjustments, timeline_clouds_recorded, timeline_point_inputs


@dataclass(frozen=True)
class InspectionReplacement:
    """Evidence captured for an inspection rebound to another face."""

    approval: dict | None = None
    mark_support: InspectionMarkSupport | None = None



def require_timeline_point_versions(context):
    """Verify the scan files used by the operation before moving its vertices."""
    adjustment, prefix = _inspection_history(context)
    if not timeline_clouds_recorded(context.root, prefix, adjustment):
        raise InvalidMeasurement("The point versions for this action were not recorded.")
    return adjustment


def _inspection_history(context):
    root = context.root
    active = active_adjustment_id(root, load_registration(root))
    adjustment = timeline_adjustments(context.history, active)[context.action.identity]
    prefix = context.history.timeline_prefix(context.action.identity)
    if adjustment is None:
        raise InvalidMeasurement("The point versions for this action were not recorded.")

    return adjustment, prefix


def _inspection_face(context, identity):
    adjustment, prefix = _inspection_history(context)
    root = context.root
    solution = resolve_survey_solution(root, adjustment)
    point_inputs = timeline_point_inputs(root, prefix, adjustment, solution=solution)
    if point_inputs is None:
        raise InvalidMeasurement("The point versions for this action were not recorded.")
    if solution.suffix is None:
        raise InvalidMeasurement("The adjustment used by this operation is no longer saved.")
    scans = load_scans(root)
    if scans is None:
        raise InvalidMeasurement("The scan list for this action is unavailable.")
    snapshot = read_project_pose_snapshot(root, solution.suffix, scans=scans)
    objects = objects_from_payload(context.document, context.base, regions=context.regions)
    inputs = FitCatalogue(objects, timeline_find_key(context.prefix, adjustment))
    audit = FaceInputAudit()
    owner, face = next(iter(owned_faces(root, adjustment, inputs, only=identity, snapshot=snapshot, audit=audit)))
    effective = restricted_face(root, face)
    clouds = AcquisitionScans.capture_placed_files(root, scans, snapshot.pose.transforms)
    fit_files = clouds.for_fit(((owner, effective),), uses_find=audit.uses_find_evidence)
    point_inputs.require_current(root, required=(source.scan for source in fit_files.sources))
    return adjustment, objects, face, effective


def _selected_split_regions(action):
    changes = action.values["faces"]
    return tuple(part for key, row in changes["after"].items() if changes["before"][key] is None
                 for part in row["face"].get("sources", ()))


def _require_vertices(context, face, selected):
    sources = tuple(source_from_record(region, context.base, face.name, context.regions) for region in selected)
    if not contains_recorded_vertices(context.root, face, sources):
        raise InvalidMeasurement(f"{face.name} does not contain the points recorded by this operation.")
    return sources


def _require_exclusions(before, after, face):
    previous_scans = before.get("excluded_scans", {})
    scans = {scan for scan, reason in after.get("excluded_scans", {}).items() if previous_scans.get(scan) != reason}
    if not scans <= {item.scan for item in face.sources}:
        raise InvalidMeasurement(f"{face.name} does not contain the scan being excluded.")
    marks = {tuple(mark) for mark in after.get("excluded_marks", ()) if mark not in before.get("excluded_marks", ())}
    if not marks <= {item.mark_key for item in face.sources}:
        raise InvalidMeasurement(f"{face.name} does not contain the Mark plane being excluded.")
    if not set(after.get("scope_photo", ())) <= set(face.photo):
        raise InvalidMeasurement(f"{face.name} does not contain the photogrammetry points in the recorded region.")


def _measured_move_replacement(context, destination):
    _, objects, owned, face = _inspection_face(context, destination)
    require_moved_mark_planes(face, context.action.values)
    sources = _require_vertices(context, face, context.action.values["selected_vertices"])
    return InspectionReplacement(mark_support=capture_inspection_mark_support(context.root, objects, owned, sources))


def retarget_region_split(context, destination):
    """Apply the saved division to another historical face that holds the selected points."""
    original = context.action
    receipt = original.values["receipt"]
    if destination == receipt["target"] or destination not in {face.id for _, face in context.objects_at_operation().faces()}:
        raise InvalidMeasurement("Choose another face that existed when this split was made.")
    _, objects, owned, effective = _inspection_face(context, destination)
    sources = _require_vertices(context, effective, original.values["selected_vertices"])
    if sum(len(source.region) for source in sources) >= sum(len(source.region) for source in face_vertex_regions(context.root, effective)):
        raise InvalidMeasurement("Choose one part of the face and leave points in the other part.")
    identity = original.creates[0].removeprefix("face:")
    saved = receipt["after"]["records"][identity]
    _require_exclusions({}, {"scope_photo": saved["photo"]}, effective)
    sibling = face_from_record({**saved, "direction": owned.direction, "made": {"by": "split", "of": destination}},
                               context.base, regions=context.regions)
    changed, regions = prepare_region_split(context.root, objects, owned, sibling)
    targets = (*changed.targets, *(target for target in original.targets if target.startswith("object:")))
    if "sibling_owner" in original.values:
        objects.move_face(identity, original.values["sibling_owner"])
    return {"targets": list(targets), "values": {**original.values, **changed.values}}, regions


def inspection_replacement(context, location, destination):
    """Keep recorded regions on their original vertices and rebind an approval."""
    action = context.action
    decision = require_inspection_decision(action) if action.kind in INSPECTION_COMMANDS else None
    kind = action.kind.removeprefix("catalogue.")
    if location[0] == "scan_origin":
        if action.kind == MOVE_MEASURED_POINTS:
            return _measured_move_replacement(context, destination)
        require_timeline_point_versions(context)
        return None
    if location[0] != "faces":
        return None
    if kind in {"move_scan_sources", "move_measured_points", "assign_mark_plane", "remove_mark_plane"}:
        require_timeline_point_versions(context)
    if decision is None and kind != "split":
        return None
    adjustment, objects, owned, face = _inspection_face(context, destination)
    if action.kind == APPROVAL:
        state = preview_measure_action(context.root, context.history.history_version, context.action.identity)
        fitted = None if state.record is None else state.record.face(destination)
        if fitted is None or fitted.plane is None:
            raise InvalidMeasurement(f"{face.name} has no fitted plane to approve.")
        return InspectionReplacement(approval=asdict(FaceApproval(adjustment, face_point_digest(context.root, face))))
    if decision is not None:
        before, after = {}, decision
        selected = tuple(decision_attachments(after))
    else:
        source = location[1]
        changes = action.values["faces"]
        before = changes["before"][source]["face"].get("decisions", {})
        after = changes["after"][source]["face"].get("decisions", {})
        selected = _selected_split_regions(action)
    _require_exclusions(before, after, face)
    if selected:
        sources = _require_vertices(context, face, selected)
        if action.kind in POINT_INSPECTIONS:
            support = capture_inspection_mark_support(context.root, objects, owned, sources)
            return InspectionReplacement(mark_support=support)
    return None
