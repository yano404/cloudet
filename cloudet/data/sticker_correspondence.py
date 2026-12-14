"""Associate measured sticker points across changes to their circle records."""

from collections import defaultdict
from dataclasses import dataclass
from math import dist


# Stored dot coordinates may differ by rounding in the last decimal places.
SAME_POINT_MM = 1e-6


@dataclass(frozen=True)
class StickerPoint:
    """A dot in scan coordinates and the fit that produced it, when known."""

    scan: str
    xyz: tuple[float, float, float] | None
    circle_key: tuple[str, int, int] | None = None
    radius_mm: float | None = None
    saved_name: str | None = None


@dataclass(frozen=True)
class StickerCorrespondence:
    """Map current rows to earlier measurements for use flags and earlier stickers for names."""

    previous_measurement_rows: dict[int, int]
    ambiguous_previous: frozenset[int]
    previous_name_rows: dict[int, int]


def correspond_stickers(previous, current):
    """Match the same circle and point first, then unique points within each scan."""
    previous_by_scan = defaultdict(list)
    for index, point in enumerate(previous):
        if point.xyz is not None:
            previous_by_scan[point.scan].append(index)

    same_point = {}
    same_circle = {}
    for index, point in enumerate(current):
        if point.xyz is None:
            continue
        candidates = [old for old in previous_by_scan[point.scan] if _coincident(point.xyz, previous[old].xyz)]
        same_point[index] = candidates
        if point.circle_key is not None:
            same_circle[index] = [old for old in candidates if previous[old].circle_key == point.circle_key]

    pairs = _unique_pairs(same_circle)
    used = set(pairs.values())
    remaining = {index: [old for old in candidates if old not in used]
                 for index, candidates in same_point.items() if index not in pairs}
    pairs.update(_unique_pairs(remaining))
    ambiguous = {old for candidates in remaining.values() for old in candidates} - set(pairs.values())
    names = _physical_names(previous, current, pairs, ambiguous)
    return StickerCorrespondence(pairs, frozenset(ambiguous), names)


def _physical_names(previous, current, pairs, ambiguous):
    """A small refit of a known circle can keep its name even if the value changed."""
    occupied = set(pairs.values()) | ambiguous
    remaining_by_id = defaultdict(list)
    remaining_by_name = defaultdict(list)
    for index, point in enumerate(previous):
        if index in occupied or point.xyz is None:
            continue
        if point.circle_key is not None:
            remaining_by_id[point.circle_key].append(index)
        if point.saved_name is not None:
            remaining_by_name[point.scan, point.saved_name].append(index)
    candidates = {}
    for index, point in enumerate(current):
        if index in pairs or point.radius_mm is None or point.xyz is None:
            continue
        origins = (remaining_by_name[point.scan, point.saved_name] if point.saved_name is not None
                   else remaining_by_id[point.circle_key])
        candidates[index] = [old for old in origins
                             if dist(previous[old].xyz, point.xyz) < point.radius_mm]
    return pairs | _unique_pairs(candidates)


def _coincident(first, second):
    return len(first) == len(second) == 3 and max(abs(a - b) for a, b in zip(first, second)) <= SAME_POINT_MM


def _unique_pairs(candidates):
    incoming = defaultdict(list)
    for index, options in candidates.items():
        for old in options:
            incoming[old].append(index)
    return {index: options[0] for index, options in candidates.items()
            if len(options) == 1 and len(incoming[options[0]]) == 1}
