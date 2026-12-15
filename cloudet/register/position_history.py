"""Replay the position catalogue and scan memberships edited in Register."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import SCANS
from cloudet.data.operations.operation_history import PROJECT_SEED, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus, OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.operations.register_inputs import (
    RegisterInput, register_input_action, register_input_values,
)
from cloudet.data.scans import DevicePosition, ScanSet, save_scans, scans_from_payload, scans_path

CREATE_POSITION = "register.position.create"
RENAME_POSITION = "register.position.rename"
MOVE_SCANS = "register.position.scans"
MOVE_CONE_FILE = "register.position.cone_file"
IMPORT_CONES = "register.position.import_cones"

_POSITION_EDIT_VERSION = 1
_LABELS = {
    CREATE_POSITION: "New position",
    RENAME_POSITION: "Rename position",
    MOVE_SCANS: "Move scans",
    MOVE_CONE_FILE: "Move cone file",
    IMPORT_CONES: "Import cone files",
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


def _replays_position_edit(action):
    """Identify position edits with sufficient evidence to replay their changes."""
    return action.kind in _LABELS and action.values.get("position_edit_version") == _POSITION_EDIT_VERSION


def is_position_edit(action):
    """Identify a position edit that only writes the scan catalogue."""
    return _replays_position_edit(action) and action.kind in (CREATE_POSITION, RENAME_POSITION, MOVE_SCANS)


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


def _updated_memberships(assignment, choices):
    memberships = {scan: position for scan, position in
                   {**assignment.memberships, **choices}.items() if position}
    known = {position.id for position in assignment.positions}
    if set(memberships.values()) - known:
        raise OperationUnavailable("A position needed for the scan membership is missing.")
    return memberships


def _apply_scan_membership(assignment, action):
    memberships = _updated_memberships(assignment, action.values["memberships"])
    events = action.values["events"]
    positions = tuple(replace(position, history=(*position.history, events[position.id]))
                      if position.id in events else position for position in assignment.positions)
    return replace(assignment, positions=positions, memberships=memberships)


def _apply_cone_import(assignment, action):
    values = action.values
    new_positions = tuple(DevicePosition(**entry) for entry in values["new_positions"])
    if {position.id for position in assignment.positions} & {position.id for position in new_positions}:
        raise OperationUnavailable("A position from the import already exists.")
    events = values["position_events"]
    positions = tuple(replace(position, history=(*position.history, *events.get(position.id, ())))
                      for position in assignment.positions)
    choices = replace(assignment, exists=assignment.exists or bool(new_positions),
                      positions=(*positions, *new_positions))
    return replace(choices, memberships=_updated_memberships(choices, values["memberships"]))


_APPLY = {CREATE_POSITION: _apply_position_creation, RENAME_POSITION: _apply_position_name,
          MOVE_SCANS: _apply_scan_membership, MOVE_CONE_FILE: _apply_scan_membership,
          IMPORT_CONES: _apply_cone_import}


def cone_import_positions(before, confirmed):
    """Store the scan choices and position events explicitly confirmed in the import."""
    current = PositionAssignments.from_scans(before)
    selected = PositionAssignments.from_scans(confirmed)
    existing = {position.id: position for position in current.positions}
    new_positions = [asdict(position) for position in selected.positions if position.id not in existing]
    events = {position.id: position.history[len(existing[position.id].history):]
              for position in selected.positions if position.id in existing and position != existing[position.id]}
    memberships = {scan: selected.memberships.get(scan, "") for scan in confirmed.ids()
                   if selected.memberships.get(scan) != current.memberships.get(scan)}
    return {"new_positions": new_positions, "position_events": events, "memberships": memberships}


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
    recorded = [action for action in history.operations if action.kind.startswith("register.position.")
                or register_input_values(action, RegisterInput.POSITIONS) is not None]
    for index in range(len(recorded) - 1, -1, -1):
        origin = register_input_values(recorded[index], RegisterInput.POSITIONS)
        if origin is not None:
            baseline = PositionAssignments.read_assignments(origin)
            recorded = recorded[index + 1:]
            break
    if baseline is None:
        return None
    if any(not _replays_position_edit(action) and action.identity not in history.undone_ids for action in recorded):
        return None
    identities = {action.identity for action in recorded if _replays_position_edit(action)}
    relevant = history.for_replay(lambda action: action.identity in identities)
    outcome = replay_operations(baseline, relevant, _APPLY)
    if any(entry.status is OperationStatus.UNAVAILABLE for entry in outcome.outcomes):
        return None
    return outcome


def prepare_position_edit(history, scans, kind, *, targets=(), values, creates=()):
    """Record a position command and project the scan catalogue it specifies."""
    current = PositionAssignments.from_scans(scans)
    values = {**values, "position_edit_version": _POSITION_EDIT_VERSION}
    records = {}
    if history is not None and history.operations:
        known = replay_position_edits(history)
        if known is None or known.state != current:
            records[RegisterInput.POSITIONS] = current.assignment_values()
    action = record_operation(kind, targets=targets, values=values, creates=creates)
    return action, _APPLY[kind](current, action).with_scans(scans), records


def save_position_edit(root, scans, kind, *, targets=(), values, creates=()):
    """Apply one position action and publish its projection under the writer lock."""
    history = read_operation_history(root)
    action, updated, records = prepare_position_edit(history, scans, kind, targets=targets, values=values, creates=creates)
    with publish_project_actions(root, (*register_input_action(records), action), (scans_path(root),)):
        save_scans(root, updated)
