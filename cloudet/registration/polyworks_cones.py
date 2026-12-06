"""Read PolyWorks probe observations without changing their exported coordinates."""

from dataclasses import dataclass, replace
from pathlib import Path
import re

from cloudet.registration.markers import DEFAULT_CLASS, MarkerSet, Observation

__all__ = [
    "PolyWorksImport",
    "PolyWorksMapping",
    "apply_mappings",
    "is_polyworks_cones",
    "merge_polyworks_cones",
    "propose_polyworks_mappings",
    "read_polyworks_cones",
    "resolve_position_cones",
]

_NAME = re.compile(r"markers_位置\s*(\d+)(?:\s*\(\d+\))?\.txt", re.IGNORECASE)
_PROBE = re.compile(r"P\d+-(T\d+)", re.IGNORECASE)


def is_polyworks_cones(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def _scans_at(scans, position):
    return [s for s in scans if s.position == position]


@dataclass(frozen=True)
class PolyWorksMapping:
    path: Path
    position: str
    scan_ids: tuple[str, ...]


def propose_polyworks_mappings(paths, scans) -> list[PolyWorksMapping]:
    mappings = []
    for path in map(Path, paths):
        match = _NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"{path.name}: expected markers_位置 N.txt")
        number = int(match[1])
        position = f"位置 {number}"
        members = _scans_at(scans, position)
        if not members:
            pattern = rf"scan_{number}[a-z]*"
            members = [s for s in scans if not s.position and re.fullmatch(pattern, s.id)]
        mappings.append(PolyWorksMapping(path, position, tuple(s.id for s in members)))
    return mappings


@dataclass
class PolyWorksImport:
    observations: list[Observation]
    files: list[str]
    notices: list[str]


def apply_mappings(scans, mappings):
    """Put the confirmed rows on the scans, rejecting conflicting selections."""
    positions = {}
    members_by_position = {}
    for mapping in mappings:
        if mapping.scan_ids and not mapping.position:
            raise ValueError(f"{mapping.path.name}: enter a position")
        if mapping.scan_ids:
            members = set(mapping.scan_ids)
            if members_by_position.setdefault(mapping.position, members) != members:
                raise ValueError(f"{mapping.position}: select the same scans in each file row for this position")
        for scan_id in mapping.scan_ids:
            scans.get(scan_id)
            if positions.setdefault(scan_id, mapping.position) != mapping.position:
                raise ValueError(f"{scan_id}: selected for two different positions")
    assigned = set(positions.values())
    return replace(scans, scans=[
        replace(scan, position=positions[scan.id]) if scan.id in positions
        else replace(scan, position="") if scan.position in assigned else scan
        for scan in scans
    ])


def read_polyworks_cones(mappings, scans) -> PolyWorksImport:
    plan = PolyWorksImport([], [], [])
    seen = set()
    for mapping in mappings:
        path, position = mapping.path, mapping.position
        members = [scans.get(sid) for sid in mapping.scan_ids]
        rows = [(i, line.strip()) for i, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), 1) if line.strip()]
        if not members:
            plan.notices.append(f"{path.name}: {position} has no scan; skipped {len(rows)} observations.")
            continue
        primary = min(members, key=lambda s: (not s.enabled, not s.fixed))
        count = 0
        for number, line in rows:
            probe, *xyz = (cell.strip() for cell in line.split(","))
            point = _PROBE.fullmatch(probe)
            if point is None or len(xyz) != 3:
                raise ValueError(f"{path.name}:{number}: expected P<number>-T<number>,x,y,z")
            marker = point[1].upper()
            if (position, marker) in seen:
                raise ValueError(f"{path.name}:{number}: {marker} appears twice at {position}")
            seen.add((position, marker))
            source = f"{path.name}:{number} ({probe})"
            plan.observations.append(Observation(primary.id, marker, tuple(map(float, xyz)),
                                                 position=position, source=source))
            count += 1
        plan.files.append(f"{path.name} · {position} → {', '.join(s.id for s in members)} · {count} cones")
    return plan


def resolve_position_cones(markers: MarkerSet | None, scans) -> MarkerSet | None:
    """Attach each position observation once using the saved scan positions."""
    if markers is None or not any(o.position for o in markers):
        return markers
    reps = scans.position_representatives()
    resolved = []
    for observation in markers:
        if not observation.position:
            resolved.append(observation)
            continue
        members = _scans_at(scans, observation.position)
        if not members and observation.use:
            raise ValueError(f"{observation.marker}: no scan for cone position {observation.position}")
        enabled = next((s for s in members if s.enabled), None)
        if enabled is not None:
            resolved.append(replace(observation, scan=reps[enabled.id]))
    return replace(markers, observations=resolved)


def merge_polyworks_cones(existing, imported, scans):
    """Replace the matching position/cone observations, retaining prior weights and use decisions."""
    def location(o):
        if o.position:
            return o.position
        scan = scans.get(o.scan) if o.scan in scans else None
        return scan.position if scan is not None else None

    def from_file(o):
        # Source stores the original filename followed by a line number and probe ID.
        return o.source.rpartition(":")[0]

    keys = {(o.position, o.marker): o for o in imported}
    replaced = set(keys)
    by_source = {(from_file(o), o.marker): key for key, o in keys.items()}
    result = []
    for o in existing:
        key = (location(o), o.marker) if o.kind == DEFAULT_CLASS else None
        if key not in replaced and o.kind == DEFAULT_CLASS and o.position:
            key = by_source.get((from_file(o), o.marker), key)
        if key not in keys:
            # Any other legacy copies of a replaced observation belong to the same position.
            if key not in replaced:
                result.append(o)
            continue
        result.append(replace(keys.pop(key), use=o.use, sigma_mm=o.sigma_mm, note=o.note))
    result.extend(replace(o, sigma_mm=0.017) for o in keys.values())
    return result
