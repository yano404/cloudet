"""Edits to the positions catalog and its scan and cone-file memberships."""

from dataclasses import replace

from cloudet.objects.position_migration import migrate_positions, resolve_position
from cloudet.objects.reference_points import load_reference_points, save_reference_points
from cloudet.registration.polyworks_cones import source_file
from cloudet.registration.scans import DevicePosition, ScanSet, load_scans, position_event, save_scans


def _file_name(observation):
    source = source_file(observation.source)
    return source if source and source not in ("markers.json", "typed", "pasted") else f"Entered cones · {observation.scan}"


def cone_files(markers, scans):
    """Group current cone observations by position ID and source file."""
    files = {}
    for obs in markers or ():
        if obs.kind != "cone":
            continue
        key = resolve_position(scans, obs).position_key
        source = _file_name(obs)
        files.setdefault((key, source), []).append(obs)
    return files


def edit_position(root, pid, name):
    migrate_positions(root)
    loaded = load_scans(root)
    scans = loaded if loaded is not None else ScanSet()
    if pid is None:
        position = DevicePosition.create(name, "position created", actor="edited")
        catalog = (*scans.positions, position)
        pid = position.id
    else:
        catalog = tuple(replace(p, name=name, history=(*p.history, position_event(f"name changed from {p.name}")))
                        if p.id == pid and p.name != name else p for p in scans.positions)
    save_scans(root, replace(scans, positions=catalog))
    return pid


def move_scans(root, pid, ids, *, replace_members=False):
    migrate_positions(root)
    scans = load_scans(root)
    moved = [s for s in scans if (s.id in ids and s.position_key != pid)
             or (replace_members and s.position_key == pid and s.id not in ids)]
    if not moved:
        return
    history = {s.position_key for s in moved} | {pid}
    text = "scan membership changed (" + ", ".join(s.id for s in moved) + ")"
    positions = tuple(replace(p, history=(*p.history, position_event(text))) if p.id in history else p
                      for p in scans.positions)
    save_scans(root, replace(scans, positions=positions, scans=[
        replace(s, position="", position_id=pid if s.id in ids else "") if s in moved else s for s in scans
    ]))


def move_cone_file(root, old, filename, pid):
    migrate_positions(root)
    scans = load_scans(root)
    state = load_reference_points(root)
    if state.unfinished:
        raise ValueError("Finish the pending cone save in Edit table… first.")
    refs = state.references
    members = scans.members(pid)
    target = min(members, key=lambda s: (not s.enabled, not s.fixed)).id if members else pid
    changed = False
    for point in refs.points:
        for i, obs in enumerate(point.observations):
            source = _file_name(obs)
            if (obs.position_key, source) != (old, filename):
                continue
            # Keep an unassigned file's storage key, even when its source scan has been moved.
            new_scan = target or obs.scan
            if any(j != i and other.scan == new_scan for j, other in enumerate(point.observations)):
                raise ValueError(f"{point.name} already has an observation there.")
            point.observations[i] = replace(obs, scan=new_scan, position="", position_id=pid)
            changed = True
    if not changed or old == pid:
        return
    event = position_event(f"cone file moved ({filename})")
    refs.edits.append({**event, "op": "move cone file", "target": filename, "before": old, "after": pid})
    save_reference_points(root, refs, based_on=state.based_on)
    catalog = tuple(replace(p, history=(*p.history, event)) if p.id in (old, pid) else p for p in scans.positions)
    save_scans(root, replace(scans, positions=catalog))
