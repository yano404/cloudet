"""Read PolyWorks probe observations without changing their exported coordinates."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import re

from cloudet.data.cone_sources import is_polyworks_cones, polyworks_position_number, source_file
from cloudet.data.markers import DEFAULT_CLASS, Observation
from cloudet.data.scans import DevicePosition, position_event

__all__ = [
    "PolyWorksImport",
    "PolyWorksMapping",
    "apply_mappings",
    "merge_polyworks_cones",
    "propose_polyworks_mappings",
    "read_polyworks_cones",
]

_PROBE = re.compile(r"P\d+-(T\d+)", re.IGNORECASE)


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
        number_text = polyworks_position_number(path.name)
        if number_text is None:
            raise ValueError(f"{path.name}: expected markers_位置 N.txt")
        number = int(number_text)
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
            source = f"{path.name}:{number} ({probe})"
            plan.observations.append(Observation(primary, marker, tuple(map(float, xyz)),
                                                 position_id=mapping.position_id, source=source))
            count += 1
        plan.files.append(f"{path.name} · {position} → {', '.join(s.id for s in members)} · {count} cones")
    return plan


def _probe_source(source):
    filename = source_file(source)
    tag = source.rpartition("(")[2].rstrip(")")
    return filename, tag.upper() if _PROBE.fullmatch(tag) else source


def merge_polyworks_cones(existing, imported, scans):
    """Update the matching reading and retain every unrelated observation."""
    def group(row):
        scan = scans.get(row.scan) if row.scan in scans else None
        position = row.position_key or (None if scan is None else scan.position_key)
        return position, row.marker

    output = list(existing)
    previous = {index: row for index, row in enumerate(output) if row.kind == DEFAULT_CLASS}
    counts = Counter(group(row) for row in imported)
    for observation in imported:
        matches = [index for index, row in previous.items()
                   if row.marker == observation.marker and _probe_source(row.source) == _probe_source(observation.source)]
        if len(matches) > 1:
            matches = [index for index in matches if previous[index].source == observation.source]
        if len(matches) != 1:
            group_key = group(observation)
            matches = [index for index, row in previous.items() if group(row) == group_key
                       and not is_polyworks_cones(source_file(row.source))]
            if len(matches) != 1 or counts[group_key] != 1:
                matches = []
        if matches:
            index = matches[0]
            row = previous.pop(index)
            output[index] = replace(observation, use=row.use, sigma_mm=row.sigma_mm, note=row.note,
                                    reading_id=row.reading_id)
        else:
            output.append(replace(observation, sigma_mm=0.017))
    return output
