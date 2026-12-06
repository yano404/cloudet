"""Read PolyWorks probe observations without changing their exported coordinates."""

from dataclasses import dataclass, replace
from pathlib import Path
import re

from cloudet.registration.markers import DEFAULT_CLASS, MarkerSet, Observation
from cloudet.registration.scans import DevicePosition, position_event

__all__ = [
    "PolyWorksImport",
    "PolyWorksMapping",
    "apply_mappings",
    "is_polyworks_cones",
    "merge_polyworks_cones",
    "propose_polyworks_mappings",
    "read_polyworks_cones",
    "resolve_position_cones",
    "source_file",
]

_NAME = re.compile(r"markers_位置\s*(\d+)(?:\s*\(\d+\))?\.txt", re.IGNORECASE)
_PROBE = re.compile(r"P\d+-(T\d+)", re.IGNORECASE)


def is_polyworks_cones(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def _scans_at(scans, position):
    alias = next((p.id for p in scans.positions if p.legacy_name == position), position)
    return scans.members(alias)


@dataclass(frozen=True)
class PolyWorksMapping:
    path: Path
    position: str
    scan_ids: tuple[str, ...]
    position_id: str = ""


def propose_polyworks_mappings(paths, scans, observations=()) -> list[PolyWorksMapping]:
    mappings = []
    known = {p.id: p for p in scans.positions}
    prior = {source_file(o.source): o.position_id for o in observations if o.position_id in known}
    for path in map(Path, paths):
        match = _NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"{path.name}: expected markers_位置 N.txt")
        number = int(match[1])
        position = f"位置 {number}"
        key = prior.get(path.name) or next((p.id for p in scans.positions if p.name == position), "")
        if key:
            position = known[key].name
        members = _scans_at(scans, key or position)
        if not members:
            pattern = rf"scan_{number}[a-z]*"
            members = [s for s in scans if not s.position_key and re.fullmatch(pattern, s.id)]
        mappings.append(PolyWorksMapping(path, position, tuple(s.id for s in members), key))
    return mappings


@dataclass
class PolyWorksImport:
    observations: list[Observation]
    files: list[str]
    notices: list[str]


def apply_mappings(scans, mappings, *, decisions=None):
    """Resolve confirmed rows to stable IDs and apply the chosen memberships."""
    catalog = {p.id: p for p in scans.positions}
    by_name = {p.name: p.id for p in catalog.values()}
    placements = {}
    members_by_position = {}
    fixed = []
    for i, mapping in enumerate(mappings):
        if not mapping.position:
            raise ValueError(f"{mapping.path.name}: enter a position")
        pid = mapping.position_id or by_name.get(mapping.position)
        actor = decisions[i] if decisions is not None else "default accepted"
        event = f"cones imported ({mapping.path.name})"
        if pid not in catalog:
            position = DevicePosition.create(mapping.position, event, actor=actor)
            if pid:
                position = replace(position, id=pid)
            pid = position.id
            by_name[mapping.position] = pid
            catalog[pid] = position
        elif decisions is not None:
            pos = catalog[pid]
            catalog[pid] = replace(pos, history=(*pos.history, position_event(event, actor)))
        members = set(mapping.scan_ids)
        if members_by_position.setdefault(pid, members) != members:
            raise ValueError(f"{mapping.position}: select the same scans in each file row for this position")
        for scan_id in mapping.scan_ids:
            scans.get(scan_id)
            if placements.setdefault(scan_id, pid) != pid:
                raise ValueError(f"{scan_id}: selected for two different positions")
        fixed.append(replace(mapping, position_id=pid))
    new = replace(scans, positions=tuple(catalog.values()), scans=[
        replace(s, position="", position_id=placements[s.id]) if s.id in placements
        else replace(s, position="", position_id="") if s.position_key in members_by_position else s
        for s in scans
    ])
    return new, fixed


def read_polyworks_cones(mappings, scans) -> PolyWorksImport:
    plan = PolyWorksImport([], [], [])
    seen = set()
    for mapping in mappings:
        path, position = mapping.path, mapping.position
        key = mapping.position_id or position
        members = [scans.get(sid) for sid in mapping.scan_ids]
        rows = [(i, line.strip()) for i, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), 1) if line.strip()]
        if not members:
            plan.notices.append(f"{path.name}: {position} has no scan; {len(rows)} observations are not used.")
        primary = min(members, key=lambda s: (not s.enabled, not s.fixed)).id if members else key
        count = 0
        for number, line in rows:
            probe, *xyz = (cell.strip() for cell in line.split(","))
            point = _PROBE.fullmatch(probe)
            if point is None or len(xyz) != 3:
                raise ValueError(f"{path.name}:{number}: expected P<number>-T<number>,x,y,z")
            marker = point[1].upper()
            if (key, marker) in seen:
                raise ValueError(f"{path.name}:{number}: {marker} appears twice at {position}")
            seen.add((key, marker))
            source = f"{path.name}:{number} ({probe})"
            plan.observations.append(Observation(primary, marker, tuple(map(float, xyz)),
                                                 position_id=mapping.position_id, source=source))
            count += 1
        plan.files.append(f"{path.name} · {position} → {', '.join(s.id for s in members)} · {count} cones")
    return plan


def source_file(source):
    return source.rpartition(":")[0] if " (" in source else source


def resolve_position_cones(markers: MarkerSet | None, scans) -> MarkerSet | None:
    """Attach each position observation once using the saved scan positions."""
    if markers is None:
        return markers
    reps = scans.position_representatives()
    resolved = []
    for observation in markers:
        if not observation.position_key:
            if not is_polyworks_cones(source_file(observation.source)):
                resolved.append(observation)
            continue
        members = _scans_at(scans, observation.position_key)
        enabled = next((s for s in members if s.enabled), None)
        if enabled is not None:
            resolved.append(replace(observation, scan=reps[enabled.id]))
    return replace(markers, observations=resolved)


def merge_polyworks_cones(existing, imported, scans):
    """Replace the matching position/cone observations, retaining prior weights and use decisions."""
    def location(o):
        if o.position_key:
            return o.position_key
        scan = scans.get(o.scan) if o.scan in scans else None
        return scan.position_key if scan is not None else None

    keys = {(o.position_key, o.marker): o for o in imported}
    replaced = set(keys)
    by_source = {(source_file(o.source), o.marker): key for key, o in keys.items()}
    result = []
    for o in existing:
        key = (location(o), o.marker) if o.kind == DEFAULT_CLASS else None
        if key not in replaced and o.kind == DEFAULT_CLASS and o.position_key:
            key = by_source.get((source_file(o.source), o.marker), key)
        if key not in keys:
            # Any other legacy copies of a replaced observation belong to the same position.
            if key not in replaced:
                result.append(o)
            continue
        result.append(replace(keys.pop(key), use=o.use, sigma_mm=o.sigma_mm, note=o.note))
    result.extend(replace(o, sigma_mm=0.017) for o in keys.values())
    return result
