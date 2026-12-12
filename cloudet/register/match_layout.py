"""Position the two ends of sticker pairs in one frame."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.constants import PHOTO_SAME_POINT_MM
from cloudet.register.photo_matching import llp_sticker_points


# Length in mm above which a pair is drawn in red.
LONG_PAIR_MM = 1.0


@dataclass(frozen=True)
class PairSegment:
    """One used pair, with both ends in the scan alignment frame."""

    photo: str
    sticker: str
    first: np.ndarray
    second: np.ndarray

    @property
    def distance_mm(self):
        """Length in mm between the two measured points."""
        return float(pair_distance(self.first, self.second))


@dataclass(frozen=True)
class MatchLayout:
    """Current positions and available pair segments for visual inspection."""

    photo: dict[str, np.ndarray]
    stickers: dict[str, np.ndarray]
    segments: dict[str, PairSegment]
    matchable: frozenset[str]
    pair_owners: dict[str, frozenset[str]]

    @property
    def paired_stickers(self):
        """Stickers with a still-valid used pair in this frame."""
        return frozenset(pair.sticker for pair in self.segments.values())

    def can_pair(self, photo, sticker):
        """Allow a free sticker or one reserved only by this photo point."""
        paired = self.segments.get(photo)
        return (photo in self.matchable and (paired is None or sticker != paired.sticker)
                and not self.pair_owners.get(sticker, set()) - {photo})

    def nearest(self, name):
        """Find the nearest placed sticker to a point with no current pair."""
        if name not in self.photo or not self.stickers:
            return None
        labels = sorted(self.stickers)
        positions = np.asarray([self.stickers[label] for label in labels])
        distances = pair_distance(self.photo[name], positions)
        index = int(np.argmin(distances))
        return labels[index], float(distances[index])

    def summary(self, names):
        """Return number, longest distance and red segments in the given scope."""
        distances = [self.segments[name].distance_mm for name in names if name in self.segments]
        return PairSummary(len(distances), max(distances, default=0.0),
                           sum(distance > LONG_PAIR_MM for distance in distances))


@dataclass(frozen=True)
class PairSummary:
    """Lengths of pairs belonging to one object face."""

    count: int
    maximum_mm: float
    long_count: int


def pair_distance(photo, stickers):
    """Measure one or more sticker distances in the same alignment frame."""
    return np.linalg.norm(np.asarray(stickers) - photo, axis=-1)


def photo_in_alignment(xyz, matches, frame):
    """Transform one photo point with the fitted frame, or the original matching frame."""
    if frame is not None:
        linear, offset = frame
        return linear @ xyz + offset
    return matches.similarity.apply(xyz[None])[0]


def match_layout(photo, markers, matches, transforms, frame):
    """Use the matching similarity and current scan transforms to draw real distances."""
    if photo is None or markers is None or matches is None or not transforms:
        return None
    measured = llp_sticker_points(markers, transforms)
    raw = {point.name: np.asarray(point.xyz, float) for point in photo.points}
    matchable = frozenset(point.name for point in photo.used())
    placed = {name: photo_in_alignment(xyz, matches, frame) for name, xyz in raw.items()}
    segments = {}
    for pair in matches.used_pairs():
        name = pair.photo
        if name not in matchable or pair.marker not in measured:
            continue
        if pair.photo_xyz is not None and np.max(np.abs(raw[name] - pair.photo_xyz)) > PHOTO_SAME_POINT_MM:
            continue
        segments[name] = PairSegment(name, pair.marker, placed[name], measured[pair.marker])
    owners = {}
    for pair in matches.pairs:
        owners.setdefault(pair.marker, set()).add(pair.photo)
    return MatchLayout(placed, measured, segments, matchable, {name: frozenset(values) for name, values in owners.items()})
