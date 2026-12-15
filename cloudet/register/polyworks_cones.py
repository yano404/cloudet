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
    alias = next((entry.id for entry in scans.positions if entry.legacy_name == position), position)
    return scans.members(alias)


@dataclass(frozen=True)
class PolyWorksMapping:
    path: Path
    position: str
    scan_ids: tuple[str, ...]
    position_id: str = ""


def propose_polyworks_mappings(paths, scans, observations=()) -> list[PolyWorksMapping]:
    """Suggest a position and scans for each file before the operator confirms."""
    mappings = []
    positions_by_id = {position.id: position for position in scans.positions}
    recorded_positions = {
        source_file(observation.source): observation.position_id
        for observation in observations if observation.position_id in positions_by_id
    }
    for path in map(Path, paths):
        number_text = polyworks_position_number(path.name)
        if number_text is None:
            raise ValueError(f"{path.name}: expected markers_位置 N.txt")
        number = int(number_text)
        position = f"位置 {number}"
        position_id = recorded_positions.get(path.name) or next(
            (entry.id for entry in scans.positions if entry.name == position), "",
        )
        if position_id:
            position = positions_by_id[position_id].name
        members = _scans_at(scans, position_id or position)
        if not members:
            pattern = rf"scan_{number}[a-z]*"
            members = [scan for scan in scans if not scan.position_key and re.fullmatch(pattern, scan.id)]
        mappings.append(PolyWorksMapping(path, position, tuple(scan.id for scan in members), position_id))
    return mappings


@dataclass
class PolyWorksImport:
    observations: list[Observation]
    files: list[str]
    notices: list[str]


def apply_mappings(scans, mappings, *, decisions=None):
    """Resolve confirmed rows to stable IDs and apply the chosen memberships."""
    positions_by_id = {position.id: position for position in scans.positions}
    by_name = {position.name: position.id for position in positions_by_id.values()}
    placements = {}
    members_by_position = {}
    confirmed = []
    for i, mapping in enumerate(mappings):
        if not mapping.position:
            raise ValueError(f"{mapping.path.name}: enter a position")
        position_id = mapping.position_id or by_name.get(mapping.position)
        actor = decisions[i] if decisions is not None else "default accepted"
        event = f"cones imported ({mapping.path.name})"
        if position_id not in positions_by_id:
            position = DevicePosition.create(mapping.position, event, actor=actor)
            if position_id:
                position = replace(position, id=position_id)
            position_id = position.id
            by_name[mapping.position] = position_id
            positions_by_id[position_id] = position
        elif decisions is not None:
            position = positions_by_id[position_id]
            positions_by_id[position_id] = replace(position, history=(*position.history, position_event(event, actor)))
        members = set(mapping.scan_ids)
        if members_by_position.setdefault(position_id, members) != members:
            raise ValueError(f"{mapping.position}: select the same scans in each file row for this position")
        for scan_id in mapping.scan_ids:
            scans.get(scan_id)
            if placements.setdefault(scan_id, position_id) != position_id:
                raise ValueError(f"{scan_id}: selected for two different positions")
        confirmed.append(replace(mapping, position_id=position_id))
    updated_scans = replace(scans, positions=tuple(positions_by_id.values()), scans=[
        replace(scan, position="", position_id=placements[scan.id]) if scan.id in placements
        else replace(scan, position="", position_id="") if scan.position_key in members_by_position else scan
        for scan in scans
    ])
    return updated_scans, confirmed


def read_polyworks_cones(mappings, scans) -> PolyWorksImport:
    """Read each confirmed file in exported coordinates with its source and position."""
    plan = PolyWorksImport([], [], [])
    for mapping in mappings:
        path, position = mapping.path, mapping.position
        position_key = mapping.position_id or position
        members = [scans.get(scan_id) for scan_id in mapping.scan_ids]
        rows = [(i, line.strip()) for i, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), 1) if line.strip()]
        if not members:
            plan.notices.append(f"{path.name}: {position} has no scan; {len(rows)} observations are not used.")
        primary = min(members, key=lambda scan: (not scan.enabled, not scan.fixed)).id if members else position_key
        count = 0
        for number, line in rows:
            probe, *xyz = (cell.strip() for cell in line.split(","))
            probe_match = _PROBE.fullmatch(probe)
            if probe_match is None or len(xyz) != 3:
                raise ValueError(f"{path.name}:{number}: expected P<number>-T<number>,x,y,z")
            marker = probe_match[1].upper()
            source = f"{path.name}:{number} ({probe})"
            plan.observations.append(Observation(primary, marker, tuple(map(float, xyz)),
                                                 position_id=mapping.position_id, source=source))
            count += 1
        plan.files.append(f"{path.name} · {position} → {', '.join(scan.id for scan in members)} · {count} cones")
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
