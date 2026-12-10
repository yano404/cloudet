"""Resolve observation membership independently of keys used to edit records."""

from dataclasses import dataclass, replace
from enum import Enum

from cloudet.data.cone_sources import is_polyworks_cones, source_file
from cloudet.data.position_migration import resolve_position


class ObservationExclusion(Enum):
    """Explain why an observation has no scan for the next adjustment."""

    UNASSIGNED = "not in a position"
    NO_ENABLED_MEMBER = "no scan at this position"


@dataclass(frozen=True)
class ObservationOwnership:
    """A recorded observation's edit key and the coordinates it can use."""

    record_key: tuple[str, str, str]
    position: str
    members: tuple[str, ...]
    adjustment_scan: str | None
    exclusion: ObservationExclusion | None

    @property
    def storage_scan(self) -> str:
        """Return the scan field used to find the original record for edits."""
        return self.record_key[1]

    def saved_pose(self, transforms, *, shared_position=False):
        """Use the saved pose of the position in its scene, or of the recorded scan."""
        if self.exclusion is ObservationExclusion.UNASSIGNED:
            return None
        if shared_position and self.position:
            return next((transforms[scan] for scan in self.members if scan in transforms), None)
        return transforms.get(self.storage_scan)


def observation_owner(scans, observation, *, marker=None, representatives=None) -> ObservationOwnership:
    """Resolve both scan-based readings and position-based probe file readings."""
    if scans is not None:
        observation = resolve_position(scans, observation)
    position = observation.position_key
    members = scans.members(position) if scans is not None and position else ()
    member_ids = tuple(scan.id for scan in members)
    enabled = next((scan.id for scan in members if scan.enabled), None)
    kind = "sticker" if observation.kind == "sticker" else "cone"
    key = (kind, observation.scan, observation.marker if marker is None else marker)

    if not position and is_polyworks_cones(source_file(observation.source)):
        return ObservationOwnership(key, "", (), None, ObservationExclusion.UNASSIGNED)
    if position and enabled is None:
        return ObservationOwnership(key, position, member_ids, None, ObservationExclusion.NO_ENABLED_MEMBER)
    if enabled and representatives is None:
        representatives = scans.position_representatives()
    adjustment_scan = representatives[enabled] if enabled else observation.scan
    return ObservationOwnership(key, position, member_ids, adjustment_scan, None)


def resolve_position_cones(markers, scans):
    """Attach usable observations to their adjustment's shared scan labels."""
    if markers is None:
        return None
    representatives = scans.position_representatives()
    resolved = []
    for observation in markers:
        owner = observation_owner(scans, observation, representatives=representatives)
        if owner.adjustment_scan is not None:
            resolved.append(observation if owner.adjustment_scan == observation.scan else
                            replace(observation, scan=owner.adjustment_scan))
    return replace(markers, observations=resolved)
