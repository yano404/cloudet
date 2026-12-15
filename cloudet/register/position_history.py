"""Replay the position catalogue and scan memberships edited in Register."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import remove_file
from cloudet.data.formats import SCANS
from cloudet.data.markers import load_markers
from cloudet.data.operations.operation_history import PROJECT_SEED, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus, OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import publish_operations, record_operation, undo_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.references import load_references
from cloudet.data.scans import DevicePosition, ScanSet, load_scans, save_scans, scans_from_payload, scans_path

CREATE_POSITION = "register.position.create"
RENAME_POSITION = "register.position.rename"
MOVE_SCANS = "register.position.scans"

_POSITION_EDIT_VERSION = 1
_LABELS = {
    CREATE_POSITION: "New position",
    RENAME_POSITION: "Rename position",
    MOVE_SCANS: "Move scans",
}


@dataclass(frozen=True)
class PositionAssignments:
    """The edits to positions, independent of all other scan attributes."""

    exists: bool
    positions: tuple[DevicePosition, ...]
    memberships: dict[str, str]

    @classmethod
    def from_scans(cls, scans):
        """Capture the part of a scan catalogue that position edits own."""
        if scans is None:
            return cls(False, (), {})
        return cls(True, scans.positions, {scan.id: scan.position_id for scan in scans if scan.position_id})

    @classmethod
    def read_assignments(cls, values):
        """Read a confirmed starting state from the recorded action."""
        return cls(values["exists"], tuple(DevicePosition(**entry) for entry in values["positions"]),
                   dict(values["memberships"]))

    def assignment_values(self):
        """Store the position choices without copying the scan records."""
        return {"exists": self.exists, "positions": [asdict(position) for position in self.positions],
                "memberships": self.memberships}

    def with_scans(self, scans):
        """Restore membership while preserving the live scans and their order."""
        current = scans if scans is not None else ScanSet()
        if self.memberships.keys() - set(current.ids()):
            raise CalculationRefused("A scan needed for the earlier position membership is missing.")
        return ScanSet([replace(scan, position_id=self.memberships.get(scan.id, "")) for scan in current],
                       self.positions)


def is_position_edit(action):
    """Identify position edits with sufficient evidence to replay their changes."""
    return action.kind in _LABELS and action.values.get("position_edit_version") == _POSITION_EDIT_VERSION


def position_action_label(action):
    """Name the saved position action in Edit › Undo."""
    return _LABELS[action.kind]


def _apply_position_creation(assignment, action):
    identity = action.creates[0].removeprefix("position:")
    if any(position.id == identity for position in assignment.positions):
        raise OperationUnavailable("The position already exists.")
    values = action.values
    position = DevicePosition(identity, values["name"], (values["events"][identity],))
    return replace(assignment, exists=True, positions=(*assignment.positions, position))


def _apply_position_name(assignment, action):
    identity = action.targets[0].removeprefix("position:")
    values = action.values
    if not any(position.id == identity for position in assignment.positions):
        raise OperationUnavailable("That device position no longer exists.")
    renamed = tuple(replace(position, name=values["name"], history=(*position.history, values["events"][identity]))
                    if position.id == identity else position for position in assignment.positions)
    return replace(assignment, positions=renamed)


def _apply_scan_membership(assignment, action):
    values = action.values
    memberships = {scan: position for scan, position in
                   {**assignment.memberships, **values["memberships"]}.items() if position}
    known = {position.id for position in assignment.positions}
    if set(memberships.values()) - known:
        raise OperationUnavailable("A position needed for the scan membership is missing.")
    events = values["events"]
    positions = tuple(replace(position, history=(*position.history, events[position.id]))
                      if position.id in events else position for position in assignment.positions)
    return replace(assignment, positions=positions, memberships=memberships)


_APPLY = {CREATE_POSITION: _apply_position_creation, RENAME_POSITION: _apply_position_name,
          MOVE_SCANS: _apply_scan_membership}


def _seed_assignments(seed):
    if seed is None:
        return None
    scans = seed.values.get("register", {}).get(SCANS.name)
    if scans is not None:
        return PositionAssignments.from_scans(scans_from_payload(Path("scans.json"), scans))
    if seed.values.get("input_versions", {}).get("scans") == {"path": None}:
        return PositionAssignments.from_scans(None)
    return None


def replay_position_edits(history):
    """Recover the position choices from the last verified starting state."""
    if history is None:
        return None
    seed = next((action for action in history.operations if action.kind == PROJECT_SEED), None)
    baseline = _seed_assignments(seed)
    recorded = [action for action in history.operations if action.kind.startswith("register.position.")]
    for index in range(len(recorded) - 1, -1, -1):
        origin = recorded[index].values.get("input_positions")
        if origin is not None:
            baseline = PositionAssignments.read_assignments(origin)
            recorded = recorded[index:]
            break
    if baseline is None:
        return None
    if any(not is_position_edit(action) and action.identity not in history.undone_ids for action in recorded):
        return None
    identities = {action.identity for action in recorded if is_position_edit(action)}
    relevant = history.for_replay(lambda action: action.identity in identities)
    outcome = replay_operations(baseline, relevant, _APPLY)
    if any(entry.status is OperationStatus.UNAVAILABLE for entry in outcome.outcomes):
        return None
    return outcome


def save_position_edit(root, scans, kind, *, targets=(), values, creates=()):
    """Apply one position action and publish its projection under the writer lock."""
    current = PositionAssignments.from_scans(scans)
    values = {**values, "position_edit_version": _POSITION_EDIT_VERSION}
    history = read_operation_history(root)
    if history is not None and history.operations:
        known = replay_position_edits(history)
        if known is None or known.state != current:
            values = {**values, "input_positions": current.assignment_values()}
    action = record_operation(kind, targets=targets, values=values, creates=creates)
    updated = _APPLY[kind](current, action).with_scans(scans)
    with publish_project_actions(root, (action,), (scans_path(root),)):
        save_scans(root, updated)


def undo_position_edit(root, identity):
    """Restore prior positions only if the current assignments are still recorded."""
    with undo_operation(root, identity, is_position_edit) as undo:
        latest = undo.history.latest_undo_candidate()
        if latest is None or latest.identity != undo.original.identity:
            raise CalculationRefused("The latest recorded action changed. Choose Undo again.")
        scans = load_scans(root)
        current = replay_position_edits(undo.history)
        if current is None or current.state != PositionAssignments.from_scans(scans):
            raise CalculationRefused("The position assignments changed outside the recorded operations.")
        undo.require_applied(current.outcomes, "The earlier position choices are not known. They were kept.")
        earlier = replay_position_edits(undo.revised)
        if earlier is None:
            raise CalculationRefused("The earlier position choices could not be reconstructed.")
        updated = earlier.state.with_scans(scans)
        removed = {position.id for position in current.state.positions} - {position.id for position in updated.positions}
        if removed:
            _require_unreferenced_positions(root, scans, removed)
        path = scans_path(root)
        with publish_operations(root, undo.history, (undo.reversal,), (path,)):
            if earlier.state.exists or updated.scans:
                save_scans(root, updated)
            else:
                remove_file(path)


def _require_unreferenced_positions(root, scans, positions):
    markers = load_markers(root)
    references = load_references(root, scans=scans)
    readings = (reading for point in references.points for reading in point.observations) if references else ()
    observations = markers.observations if markers else ()
    if any(row.position_id in positions for row in (*readings, *observations)):
        raise CalculationRefused("A cone or marker still uses this position. Move it before undoing the position.")
