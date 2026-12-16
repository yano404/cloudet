"""Replay the selected exclusions, fit scope and acceptance of a face."""

from dataclasses import replace
from functools import partial

from cloudet.data.face_decision_records import decision_attachments, read_decisions
from cloudet.data.object_face_records import saved_face_decision_values, source_from_record
from cloudet.data.operations.operation_updates import record_operation


APPROVAL = "catalogue.approval"
SCOPE = "catalogue.fit_scope"
FIT_SCOPE_LABEL = "Fit plane in region"
EXCLUDE_SCAN = "catalogue.scan_exclusion"
EXCLUDE_MARK = "catalogue.mark_exclusion"
EXCLUDE_REGION = "catalogue.region_exclusion"
INSPECTION_COMMANDS = frozenset((APPROVAL, SCOPE, EXCLUDE_SCAN, EXCLUDE_MARK, EXCLUDE_REGION))


def record_inspection_decision(face, name, revised, *, mark_support=None):
    """Save the fields changed by the particular decision and their evidence."""
    kind = f"catalogue.{name}"
    previous = saved_face_decision_values(face.decisions)
    candidate = saved_face_decision_values(revised)
    selected = _inspection_selection(kind, previous, candidate)
    marks = tuple(f"mark:{scan}:{plane}" for scan, plane in selected.get("excluded_marks", ()))
    scans = dict.fromkeys((*selected.get("excluded_scans", {}), *(source["scan"] for source in decision_attachments(selected))))
    targets = (f"face:{face.id}", *(f"scan:{scan}" for scan in scans), *marks,
               *(f"photo:{name}" for name in selected.get("scope_photo", ())))
    values = {"decision": selected}
    if mark_support is not None:
        values["mark_support"] = mark_support
    return record_operation(kind, targets=targets, values=values)


def _inspection_selection(kind, previous, selected):
    if kind == APPROVAL:
        return {"approved": selected["approved"]} if "approved" in selected else {}
    if kind == SCOPE:
        return {name: selected[name] for name in ("scope", "scope_photo") if name in selected}
    if kind == EXCLUDE_SCAN:
        existing = previous.get("excluded_scans", {})
        return {"excluded_scans": {scan: value for scan, value in selected["excluded_scans"].items()
                                   if existing.get(scan) != value}}
    if kind == EXCLUDE_MARK:
        existing = previous.get("excluded_marks", ())
        return {"excluded_marks": [mark for mark in selected["excluded_marks"] if mark not in existing]}
    count = len(previous.get("excluded_regions", ()))
    return {"excluded_regions": selected["excluded_regions"][count:]}


def apply_inspection_decision(face, operation, base, regions):
    """Change only the recorded decision, keeping independent choices on the face."""
    read_source = partial(source_from_record, base=base, where=face.name, regions=regions, listing=True)
    selected = read_decisions(operation.values["decision"], read_source)
    previous = face.decisions
    kind = operation.kind
    values = {"approved": selected.approved}
    if kind == SCOPE:
        values.update(scope=selected.scope, scope_photo=selected.scope_photo)
    elif kind == EXCLUDE_SCAN:
        values["excluded_scans"] = {**previous.excluded_scans, **selected.excluded_scans}
    elif kind == EXCLUDE_MARK:
        values["excluded_marks"] = tuple(dict.fromkeys((*previous.excluded_marks, *selected.excluded_marks)))
    elif kind == EXCLUDE_REGION:
        values["excluded_regions"] = (*previous.excluded_regions, *selected.excluded_regions)
    face.decisions = replace(previous, **values)
