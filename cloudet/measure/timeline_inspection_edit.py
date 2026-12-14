"""Verify inspection changes against the chosen face's historical evidence."""

from collections import defaultdict
from dataclasses import asdict

import numpy as np

from cloudet.data.face_decisions import FaceApproval
from cloudet.data.face_decision_records import decision_attachments
from cloudet.data.files import capture_reads
from cloudet.data.object_face_records import source_from_record
from cloudet.data.object_storage import objects_from_payload
from cloudet.data.pose_files import active_adjustment_id, read_project_pose_snapshot
from cloudet.data.registration_files import load_registration
from cloudet.measure.face_inputs import FitCatalogue, measured_faces
from cloudet.data.survey.face_scope import face_point_digest
from cloudet.measure.face_source_points import source_vertex_numbers
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_solution import resolve_survey_solution
from cloudet.data.operations.find_history import timeline_find_key
from cloudet.measure.timeline import preview_measure_action
from cloudet.measure.timeline_placements import timeline_adjustments, timeline_clouds_recorded


_INSPECTION_KINDS = {"approval", "fit_scope", "scan_exclusion", "mark_exclusion", "region_exclusion", "split"}


def require_timeline_point_versions(context):
    """Verify the scan files used by the operation before moving its vertices."""
    root = context.root
    active = active_adjustment_id(root, load_registration(root))
    adjustment = timeline_adjustments(context.history, active)[context.action.identity]
    prefix = context.history.timeline_prefix(context.action.identity)
    if adjustment is None or not timeline_clouds_recorded(root, prefix, adjustment):
        raise InvalidMeasurement("The point versions for this action were not recorded.")
    return adjustment


def _inspection_face(context, identity):
    root = context.root
    adjustment = require_timeline_point_versions(context)
    solution = resolve_survey_solution(root, adjustment)
    if solution.suffix is None:
        raise InvalidMeasurement("The adjustment used by this operation is no longer saved.")
    snapshot = read_project_pose_snapshot(root, solution.suffix)
    objects = objects_from_payload(context.document, context.base)
    inputs = FitCatalogue(objects, timeline_find_key(context.prefix, adjustment))
    _, face = next(iter(measured_faces(root, adjustment, inputs, only=identity, snapshot=snapshot)))
    return adjustment, face


def _selected_regions(action, source):
    changes = action.values["faces"]
    before = changes["before"][source]["face"].get("decisions", {})
    after = changes["after"][source]["face"].get("decisions", {})
    if action.kind == "catalogue.fit_scope":
        return after.get("scope", ())
    if action.kind == "catalogue.region_exclusion":
        return tuple(item["region"] for item in after.get("excluded_regions", ())
                     if item not in before.get("excluded_regions", ()))
    if action.kind == "catalogue.split":
        return tuple(part for key, row in changes["after"].items() if changes["before"][key] is None
                     for part in row["face"].get("sources", ()))
    return ()


def _require_vertices(context, face, selected):
    indexed = defaultdict(list)
    with capture_reads() as records:
        for source in face.sources:
            indexed[source.scan].append(source_vertex_numbers(context.root, source, records))
        for region in selected:
            source = source_from_record(region, context.base, face.name)
            points = source_vertex_numbers(context.root, source, records)
            parts = indexed.get(source.scan, ())
            if not parts or not np.isin(points, np.concatenate(parts)).all():
                raise InvalidMeasurement(f"{face.name} does not contain the points recorded by this operation.")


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


def inspection_replacement(context, location, destination):
    """Keep recorded regions on their original vertices and rebind an approval."""
    kind = context.action.kind.removeprefix("catalogue.")
    if location[0] != "faces":
        return None
    if kind in {"move_scan_sources", "move_measured_points", "assign_mark_plane", "remove_mark_plane"}:
        require_timeline_point_versions(context)
    if kind not in _INSPECTION_KINDS:
        return None
    adjustment, face = _inspection_face(context, destination)
    if kind == "approval":
        state = preview_measure_action(context.root, context.history.history_version, context.action.identity)
        fitted = None if state.record is None else state.record.face(destination)
        if fitted is None or fitted.plane is None:
            raise InvalidMeasurement(f"{face.name} has no fitted plane to approve.")
        return asdict(FaceApproval(adjustment, face_point_digest(context.root, face)))
    source = location[1]
    if "decision" in context.action.values:
        before, after = {}, context.action.values["decision"]
        selected = tuple(decision_attachments(after))
    else:
        changes = context.action.values["faces"]
        before = changes["before"][source]["face"].get("decisions", {})
        after = changes["after"][source]["face"].get("decisions", {})
        selected = _selected_regions(context.action, source)
    _require_exclusions(before, after, face)
    if selected:
        _require_vertices(context, face, selected)
    return None
