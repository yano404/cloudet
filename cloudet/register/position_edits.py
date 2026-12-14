"""Edits to the positions catalog and its scan and cone-file memberships."""

from dataclasses import replace

from cloudet.data.device_positions import position_update_paths
from cloudet.data.files import project_writer
from cloudet.data.observation_ownership import observation_owner
from cloudet.data.operations.operation_updates import publish_authored_operation, record_operation
from cloudet.register.reference_points import load_reference_points, save_reference_points
from cloudet.data.cone_sources import source_file
from cloudet.data.scans import DevicePosition, ScanSet, load_scans, position_event, save_scans, scans_path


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
    loaded = load_scans(root)
    scans = loaded if loaded is not None else ScanSet()
    if pid is None:
        position = DevicePosition.create(name, "position created", actor="edited")
        catalog = (*scans.positions, position)
        pid = position.id
        operation = record_operation("register.position.create", creates=(f"position:{pid}",), values={"name": name})
    else:
        position = next((entry for entry in scans.positions if entry.id == pid), None)
        if position is None:
            raise ValueError("That device position no longer exists.")
        if position.name == name:
            return pid
        event = position_event(f"name changed from {position.name}")
        renamed = replace(position, name=name, history=(*position.history, event))
        catalog = tuple(renamed if entry.id == pid else entry for entry in scans.positions)
        operation = record_operation("register.position.rename", targets=(f"position:{pid}",), values={"name": name})
    with publish_authored_operation(root, operation, (scans_path(root),)):
        save_scans(root, replace(scans, positions=catalog))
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
    positions = tuple(replace(p, history=(*p.history, position_event(text))) if p.id in history else p
                      for p in scans.positions)
    members = {scan_id: (pid if scan_id in ids else "") for scan_id in moved_ids}
    operation = record_operation("register.position.scans", targets=tuple(f"scan:{scan_id}" for scan_id in sorted(members)),
                                 values={"memberships": members})
    updated = [replace(scan, position_id=members[scan.id]) if scan.id in members else scan for scan in scans]
    with publish_authored_operation(root, operation, (scans_path(root),)):
        save_scans(root, replace(scans, positions=positions, scans=updated))


def move_cone_file(root, old, filename, pid):
    """Save the cone assignment and the position history together."""
    if old == pid:
        return
    with project_writer(root):
        scans = load_scans(root)
        state = load_reference_points(root)
        changes = _cone_moves(scans, state.references, old, filename, pid)
        if changes:
            operation = record_operation("register.position.cone_file",
                                         targets=tuple(f"cone:{row.reading_id}" for row in changes.values()),
                                         values={"filename": filename, "before": old, "position": pid,
                                                 "scans": {row.reading_id: row.scan for row in changes.values()}})
            with publish_authored_operation(root, operation, position_update_paths(root)):
                _save_cone_move(root, old, filename, pid, changes)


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
            if any(j != i and changes.get((point.name, j), other).scan == new_scan
                   for j, other in enumerate(point.observations)):
                raise ValueError(f"{point.name} already has an observation there.")
            changes[point.name, i] = replace(obs, scan=new_scan, position_id=pid)
    return changes


def _save_cone_move(root, old, filename, pid, changes):
    scans = load_scans(root)
    state = load_reference_points(root)
    refs = state.references
    for point in refs.points:
        point.observations = [changes.get((point.name, index), observation)
                              for index, observation in enumerate(point.observations)]
    event = position_event(f"cone file moved ({filename})")
    refs.edits.append({**event, "op": "move cone file", "target": filename, "before": old, "after": pid})
    save_reference_points(root, refs, based_on=state.based_on)
    catalog = tuple(replace(p, history=(*p.history, event)) if p.id in (old, pid) else p for p in scans.positions)
    save_scans(root, replace(scans, positions=catalog))
