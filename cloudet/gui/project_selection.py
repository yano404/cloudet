"""Identify selections independently of the rows and views displaying them."""

from dataclasses import dataclass, field

from cloudet.data.object_faces import SourceIdentity


@dataclass(frozen=True)
class ObjectKey:
    """A saved object, or the unassigned scope when its ID is absent."""

    identity: str | None


@dataclass(frozen=True)
class FaceKey:
    """The globally unique ID of an object face."""

    identity: str


@dataclass(frozen=True)
class FaceInputKey:
    """A face's measured source, or its photogrammetry group."""

    face: str
    source: SourceIdentity | None = None


@dataclass(frozen=True)
class ConstructionKey:
    """A constructed or measured result shown in the Build catalogue."""

    identity: str | None


@dataclass(frozen=True)
class PhotoPointKey:
    """A photogrammetry point, or its unassigned group."""

    name: str | None


@dataclass(frozen=True)
class ReferenceConeKey:
    """The reference cones, one cone, or one of its scan observations."""

    name: str | None = None
    scan: str | None = None


@dataclass(frozen=True)
class MarkerKey:
    """A sticker selected on a face or observed in a scan."""

    name: str
    scan: str | None = None
    face: str | None = None


@dataclass(frozen=True)
class PlaneKey:
    """A Mark plane identified within the scan that contains it."""

    scan: str
    identity: int


@dataclass(frozen=True)
class CircleKey:
    """A fitted circle on a Mark plane, including circles used as stickers."""

    scan: str
    plane: int
    index: int

    @property
    def record_key(self):
        """Return the key used by the Mark observation records."""
        return self.scan, self.plane, self.index


@dataclass(frozen=True)
class ScanKey:
    """A scan independent of the device position that contains it."""

    identity: str


@dataclass(frozen=True)
class PositionKey:
    """A device position, including the overview and unassigned group."""

    identity: str | None


@dataclass(frozen=True)
class ConeFileKey:
    """A cone source file, optionally narrowed to an observation it contains."""

    position: str
    filename: str
    marker: str | None = None


@dataclass(frozen=True)
class PositionStickerKey:
    """A position's stickers, or the named sticker seen there."""

    position: str
    name: str | None = None


@dataclass(frozen=True)
class SolutionKey:
    """A solution selected for inspection or comparison."""

    identity: str


@dataclass(frozen=True)
class OverlapKey:
    """An unordered scan pair and, optionally, the face open in Review."""

    pair: tuple[str, str]
    face: int | None = None
    placement: str = "joint"

    def __post_init__(self):
        object.__setattr__(self, "pair", tuple(sorted(self.pair)))

    def matches(self, pair):
        """Test identity independently of which scan's branch is visible."""
        return self.pair == tuple(sorted(pair))


@dataclass(frozen=True)
class ObservationKey:
    """An observation identified by its persisted use and note key."""

    record: tuple[str, ...]


SelectionKey = (
    ObjectKey | FaceKey | FaceInputKey | PhotoPointKey | ReferenceConeKey | MarkerKey | OverlapKey | ObservationKey
    | PlaneKey | CircleKey | ScanKey | PositionKey | ConeFileKey | PositionStickerKey | SolutionKey | ConstructionKey
)
POSITION_TYPES = (ScanKey, PositionKey, ConeFileKey, PositionStickerKey)


@dataclass(frozen=True)
class ProjectSelection:
    """The selected items and the current item within that selection."""

    keys: tuple[SelectionKey, ...] = field(default_factory=tuple)
    current: SelectionKey | None = None

    @property
    def photo_names(self):
        """Return the selected photogrammetry point names."""
        return {key.name for key in self.of_type(PhotoPointKey) if key.name is not None}

    def mark_plane_ids(self, scan):
        """Return the chosen plane IDs for the visible Mark scan."""
        return {key.identity for key in self.of_type(PlaneKey) if key.scan == scan}

    def of_type(self, key_type):
        """Return the selected items of a kind in selection order."""
        return tuple(key for key in self.keys if isinstance(key, key_type))

    def first(self, key_type):
        """Return the current item of a kind, or its first selected item."""
        if isinstance(self.current, key_type):
            return self.current
        return next((key for key in self.keys if isinstance(key, key_type)), None)

    def replace(self, key_types, keys, *, current=None):
        """Replace the items owned by one selector, retaining other selections."""
        kept = tuple(key for key in self.keys if not isinstance(key, key_types))
        selected = tuple(dict.fromkeys(keys))
        if current not in kept + selected:
            current = self.current if not selected and self.current in kept else next(iter(selected or kept), None)
        return ProjectSelection(kept + selected, current)

    def retaining(self, available):
        """Drop removed keys while keeping the current key if it still exists."""
        keys = tuple(key for key in self.keys if available(key))
        return ProjectSelection(keys, self.current if self.current in keys else next(iter(keys), None))
