"""Read PolyWorks probe observations without changing their exported coordinates."""

from dataclasses import dataclass, replace
from pathlib import Path
import re

from cloudet.registration.markers import DEFAULT_CLASS, MarkerSet, Observation

__all__ = ["is_polyworks_cones", "read_polyworks_cones", "resolve_position_cones", "merge_polyworks_cones"]

_NAME = re.compile(r"markers_位置\s+(\d+)(?:\s*\(\d+\))?\.txt", re.IGNORECASE)
_PROBE = re.compile(r"P\d+-(T\d+)", re.IGNORECASE)


def is_polyworks_cones(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def _scans_at(scans, position):
    explicit = [s for s in scans if s.position == position]
    if explicit:
        return explicit
    number = position.removeprefix("位置 ")
    return [s for s in scans if not s.position and number.isdecimal() and s.id == f"scan_{number}"]


@dataclass
class PolyWorksImport:
    observations: list[Observation]
    files: list[str]
    notices: list[str]


def read_polyworks_cones(paths, scans) -> PolyWorksImport:
    plan = PolyWorksImport([], [], [])
    seen = set()
    for path in map(Path, paths):
        match = _NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"{path.name}: expected markers_位置 N.txt")
        position = f"位置 {int(match[1])}"
        members = _scans_at(scans, position)
        rows = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not members:
            plan.notices.append(f"{path.name}: {position} has no scan; skipped {len(rows)} observations.")
            continue
        primary = next((s for s in members if s.enabled and s.fixed), next((s for s in members if s.enabled), members[0]))
        count = 0
        for number, line in enumerate(rows, 1):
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
    """Attach each position observation once, including when its stored scan is disabled."""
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
        if scan is None:
            return None
        if scan.position:
            return scan.position
        match = re.fullmatch(r"scan_(\d+)", scan.id)
        return f"位置 {int(match[1])}" if match else None

    keys = {(o.position, o.marker): o for o in imported}
    replaced = set(keys)
    result = []
    for o in existing:
        key = (location(o), o.marker) if o.kind == DEFAULT_CLASS else None
        if key not in keys:
            # Any other legacy copies of a replaced observation belong to the same position.
            if key not in replaced:
                result.append(o)
            continue
        result.append(replace(keys.pop(key), use=o.use, sigma_mm=o.sigma_mm, note=o.note))
    result.extend(replace(o, sigma_mm=0.017) for o in keys.values())
    return result
