"""Validate the recorded decisions made from Measure's Inspect workspace."""

from cloudet.data.adjustment_ids import valid_adjustment_id
from cloudet.data.catalogue_record_rules import require_catalogue_command_values
from cloudet.data.files import is_sha256_digest
from cloudet.data.records import InvalidRecord, is_nonblank_string


APPROVAL = "catalogue.approval"
SCOPE = "catalogue.fit_scope"
EXCLUDE_SCAN = "catalogue.scan_exclusion"
EXCLUDE_MARK = "catalogue.mark_exclusion"
EXCLUDE_REGION = "catalogue.region_exclusion"
MOVE_MEASURED_POINTS = "catalogue.move_measured_points"
REGION_SPLIT = "catalogue.split"
POINT_INSPECTIONS = frozenset((SCOPE, EXCLUDE_REGION))
POINT_EDITS = frozenset((MOVE_MEASURED_POINTS, REGION_SPLIT))
POINT_STEPS = "preceding_point_steps"

_DECISION_FIELDS = {
    APPROVAL: {"approved"},
    SCOPE: {"scope", "scope_photo"},
    EXCLUDE_SCAN: {"excluded_scans"},
    EXCLUDE_MARK: {"excluded_marks"},
    EXCLUDE_REGION: {"excluded_regions"},
}
INSPECTION_COMMANDS = frozenset(_DECISION_FIELDS)


def _region(value):
    if not isinstance(value, dict) or value.get("kind") != "pick" or not is_nonblank_string(value.get("scan")):
        return False
    attachment = value.get("region")
    return (isinstance(attachment, dict) and is_nonblank_string(attachment.get("file"))
            and type(attachment.get("n")) is int and attachment["n"] >= 0 and is_sha256_digest(attachment.get("sha256")))


def _exclusion(value):
    return (isinstance(value, dict) and isinstance(value.get("reason"), str)
            and value.keys() <= {"reason", "difference_mm", "probability"}
            and all(value.get(key) is None or type(value[key]) in (int, float) for key in ("difference_mm", "probability")))


def _approval(value):
    return (isinstance(value, dict) and value.keys() == {"adjustment", "point_digest"}
            and valid_adjustment_id(value.get("adjustment")) and is_sha256_digest(value.get("point_digest")))


def _marks(value):
    return isinstance(value, list) and all(isinstance(mark, list) and len(mark) == 2
                                           and is_nonblank_string(mark[0]) and type(mark[1]) is int for mark in value)


def _scans(value):
    return isinstance(value, dict) and all(is_nonblank_string(scan) and _exclusion(reason) for scan, reason in value.items())


def _regions(value):
    return isinstance(value, list) and all(isinstance(item, dict) and item.keys() == {"region", "reason"}
                                           and _region(item["region"]) and _exclusion(item["reason"]) for item in value)


_FIELD_CHECKS = {
    "approved": _approval,
    "scope": lambda value: isinstance(value, list) and all(map(_region, value)),
    "scope_photo": lambda value: isinstance(value, list) and all(map(is_nonblank_string, value)),
    "excluded_scans": _scans,
    "excluded_marks": _marks,
    "excluded_regions": _regions,
}


def require_inspection_decision(operation):
    """Return one current decision, rejecting alternate representations and unbound point choices."""
    target = operation.targets[0] if operation.targets else None
    if (not isinstance(target, str) or not target.startswith("face:")
            or not is_nonblank_string(target.removeprefix("face:"))):
        raise InvalidRecord(f"{operation.kind}: the recorded Inspect decision must start with a face identity.")
    values = operation.values
    require_catalogue_command_values(values)
    decision = values.get("decision")
    if (not isinstance(decision, dict) or not decision.keys() <= _DECISION_FIELDS[operation.kind]
            or (operation.kind == SCOPE and bool(decision) and decision.keys() != _DECISION_FIELDS[SCOPE])):
        raise InvalidRecord(f"{operation.kind}: expected the recorded Inspect decision without a face difference.")
    if any(not _FIELD_CHECKS[field](value) for field, value in decision.items()):
        raise InvalidRecord(f"{operation.kind}: the recorded Inspect decision has invalid values.")
    if uses_point_steps(operation):
        _require_point_steps(operation)
    if "mark_support" in values:
        marks = values["mark_support"]
        if not isinstance(marks, dict) or any(not is_sha256_digest(key) or (item is not None and not _region(item))
                                               for key, item in marks.items()):
            raise InvalidRecord(f"{operation.kind}: the saved Mark vertices are invalid.")
    return decision


def uses_point_steps(operation):
    """Identify operations that depend on the assignment of earlier vertices."""
    return operation.kind in POINT_INSPECTIONS or operation.kind in POINT_EDITS


def _require_point_steps(operation):
    version = operation.values.get(POINT_STEPS)
    if version != "" and not is_sha256_digest(version):
        raise InvalidRecord(f"{operation.kind}: the point ownership version was not recorded correctly.")


def _matches_moved_scans(operation, selected):
    moved = operation.values.get("scan_sources")
    if not isinstance(moved, list) or any(
            not isinstance(source, dict) or not is_nonblank_string(source.get("scan")) for source in moved):
        return False
    scans = {source["scan"] for source in selected}
    targets = {target.removeprefix("scan:") for target in operation.targets if target.startswith("scan:")}
    return bool(scans) and len(scans) == len(selected) and scans == targets == {source["scan"] for source in moved}


def _require_region_split(operation, selected):
    identity_error = f"{operation.kind}: the recorded split face identities do not match."
    try:
        target = operation.targets[0]
        receipt = operation.values["receipt"]
        after = receipt["after"]
        faces = after["faces"]
        retained, sibling = faces
        created, = operation.creates
        original = receipt["before"]["original"]["face"]["id"]
        records = after["records"]
        retained_id = records[retained]["id"]
        sibling_id = records[sibling]["id"]
    except (KeyError, IndexError, TypeError, ValueError):
        raise InvalidRecord(identity_error) from None
    if (not isinstance(faces, list) or not is_nonblank_string(retained) or not is_nonblank_string(sibling)
            or retained == sibling
            or target != f"face:{retained}" or retained != receipt.get("target")
            or retained != original or retained != retained_id
            or created != f"face:{sibling}" or sibling != sibling_id):
        raise InvalidRecord(identity_error)
    assigned = records[sibling].get("sources")
    if not isinstance(assigned, list) or not all(map(_region, assigned)) or assigned != selected:
        raise InvalidRecord(f"{operation.kind}: the selected vertices do not match the recorded sources.")


def require_inspection_commands(operations):
    """Check Inspect decisions and saved point versions even when suppressed."""
    for operation in operations:
        if operation.kind in INSPECTION_COMMANDS:
            require_inspection_decision(operation)
        elif operation.kind in POINT_EDITS:
            _require_point_steps(operation)
            selected = operation.values.get("selected_vertices")
            if not isinstance(selected, list) or not all(map(_region, selected)):
                raise InvalidRecord(f"{operation.kind}: the selected vertices were not recorded correctly.")
            if operation.kind == REGION_SPLIT:
                _require_region_split(operation, selected)
            elif not _matches_moved_scans(operation, selected):
                raise InvalidRecord(f"{operation.kind}: the selected vertices do not match the recorded sources.")
