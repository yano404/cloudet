"""Edits to the positions catalog and its scan and cone-file memberships."""

from dataclasses import replace
from uuid import uuid4

from cloudet.data.device_positions import position_update_paths
from cloudet.data.files import project_writer
from cloudet.data.observation_ownership import observation_owner
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.operation_updates import publish_operations, undo_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.operations.register_inputs import RegisterInput, register_input_action
from cloudet.data.cone_sources import source_file
from cloudet.data.scans import DevicePosition, load_scans, position_event, save_scans
from cloudet.register.position_history import (
    CREATE_POSITION, MOVE_CONE_FILE, MOVE_SCANS, RENAME_POSITION, is_cone_file_move, prepare_position_edit,
    restore_position_assignments, save_position_edit,
)
from cloudet.register.reference_history import probe_action_values, restore_probe_readings
from cloudet.register.reference_points import ProbeEdit, load_reference_points, save_reference_points


def _file_name(observation):
    source = source_file(observation.source)
    return source if source and source not in ("markers.json", "typed", "pasted") else f"Entered cones · {observation.scan}"


def cone_files(markers, scans):
    """Group current cone observations by position ID and source file."""
    files = {}
    for obs in markers or ():
        if obs.kind != "cone":
            continue
        key = observation_owner(scans, obs).position
        source = _file_name(obs)
        files.setdefault((key, source), []).append(obs)
    return files


def edit_position(root, pid, name):
    """Save a change to the position catalog."""
    with project_writer(root):
        return _edit_position(root, pid, name)


def _edit_position(root, pid, name):
    scans = load_scans(root)
    if pid is None:
        position = DevicePosition.create(name, "position created", actor="edited")
        pid = position.id
        save_position_edit(root, scans, CREATE_POSITION, creates=(f"position:{pid}",),
                           values={"name": name, "events": {pid: position.history[0]}})
    else:
        catalogue = () if scans is None else scans.positions
        position = next((entry for entry in catalogue if entry.id == pid), None)
        if position is None:
            raise ValueError("That device position no longer exists.")
        if position.name == name:
            return pid
        event = position_event(f"name changed from {position.name}")
        save_position_edit(root, scans, RENAME_POSITION, targets=(f"position:{pid}",),
                           values={"name": name, "events": {pid: event}})
    return pid


def move_scans(root, pid, ids, *, replace_members=False):
    """Save the scan memberships chosen for a position."""
    with project_writer(root):
        return _move_scans(root, pid, ids, replace_members=replace_members)


def _move_scans(root, pid, ids, *, replace_members=False):
    scans = load_scans(root)
    if scans is None:
        return
    moved = [s for s in scans if (s.id in ids and s.position_key != pid)
             or (replace_members and s.position_key == pid and s.id not in ids)]
    if not moved:
        return
    history = {s.position_key for s in moved} | {pid}
    moved_ids = {scan.id for scan in moved}
    text = "scan membership changed (" + ", ".join(s.id for s in moved) + ")"
    events = {position.id: position_event(text) for position in scans.positions if position.id in history}
    members = {scan_id: (pid if scan_id in ids else "") for scan_id in moved_ids}
    save_position_edit(root, scans, MOVE_SCANS, targets=tuple(f"scan:{scan_id}" for scan_id in sorted(members)),
                       values={"memberships": members, "events": events})


def move_cone_file(root, old, filename, pid):
    """Save the cone assignment and the position history together."""
    if old == pid:
        return
    with project_writer(root):
        scans = load_scans(root)
        state = load_reference_points(root)
        refs = state.references
        changes = _cone_moves(scans, refs, old, filename, pid)
        if not changes:
            return
        history = read_operation_history(root)
        readings = []
        for point_index, point in enumerate(refs.points):
            for index, reading in enumerate(point.observations):
                if (after := changes.get((point.name, index))) is not None:
                    readings.append(ProbeEdit(point.name, reading, point_index, index, point.name, after))
        event = position_event(f"cone file moved ({filename})")
        probes, probe_inputs = probe_action_values(history, readings)
        values = {"filename": filename, "memberships": {},
                  "events": {position.id: event for position in scans.positions if position.id in (old, pid)},
                  **probes}
        targets = tuple(f"cone:{edit.reading.reading_id}" for edit in readings)
        operation, updated, inputs = prepare_position_edit(history, scans, MOVE_CONE_FILE, targets=targets, values=values)
        for point in refs.points:
            point.observations = [changes.get((point.name, index), reading)
                                  for index, reading in enumerate(point.observations)]
        refs.edits.append({**event, "op": "move cone file", "target": filename, "before": old, "after": pid})
        imports = register_input_action({**inputs, RegisterInput.PROBES: probe_inputs})
        with publish_project_actions(root, (*imports, operation), position_update_paths(root)):
            save_reference_points(root, refs, based_on=state.based_on)
            save_scans(root, updated)


def undo_cone_file_move(root, identity):
    """Restore the recorded probe readings and affected position events together."""
    with undo_operation(root, identity, is_cone_file_move) as undo:
        scans = load_scans(root)
        restored_scans = restore_position_assignments(undo.history, undo.original, scans).with_scans(scans)
        state = load_reference_points(root)
        restored = restore_probe_readings(undo.history, undo.original, state.references, restored_at=undo.reversal.created)
        with publish_operations(root, undo.history, (undo.reversal,), position_update_paths(root)):
            save_reference_points(root, restored, based_on=state.based_on)
            save_scans(root, restored_scans)


def _cone_moves(scans, refs, old, filename, pid):
    members = scans.members(pid)
    target = min(members, key=lambda s: (not s.enabled, not s.fixed)).id if members else pid
    changes = {}
    for point in refs.points:
        for i, obs in enumerate(point.observations):
            source = _file_name(obs)
            if (observation_owner(scans, obs, marker=point.name).position, source) != (old, filename):
                continue
            # Keep an unassigned file's storage key, even when its source scan has been moved.
            new_scan = target or obs.scan
            changes[point.name, i] = replace(obs, scan=new_scan, position_id=pid,
                                             reading_id=obs.reading_id or uuid4().hex)
    return changes
