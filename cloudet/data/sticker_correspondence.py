"""Associate measured sticker points across changes to their circle records."""

from collections import defaultdict
from dataclasses import dataclass


# Stored dot coordinates may differ by rounding in the last decimal places.
SAME_POINT_MM = 1e-6


@dataclass(frozen=True)
class StickerPoint:
    """A dot in scan coordinates and the fit that produced it, when known."""

    scan: str
    xyz: tuple[float, float, float] | None
    circle_key: tuple[str, int, int] | None = None


@dataclass(frozen=True)
class StickerCorrespondence:
    """Unique matches indexed by current row, with the ambiguous previous rows."""

    previous_by_current: dict[int, int]
    ambiguous_previous: frozenset[int]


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
    return StickerCorrespondence(pairs, frozenset(ambiguous))


def _coincident(first, second):
    return len(first) == len(second) == 3 and max(abs(a - b) for a, b in zip(first, second)) <= SAME_POINT_MM


def _unique_pairs(candidates):
    incoming = defaultdict(list)
    for index, options in candidates.items():
        for old in options:
            incoming[old].append(index)
    return {index: options[0] for index, options in candidates.items()
            if len(options) == 1 and len(incoming[options[0]]) == 1}
