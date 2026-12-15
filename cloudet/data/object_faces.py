"""Named object faces and the scan regions or Mark planes that define them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cloudet.data.face_decisions import FaceDecisions


def qualified_face_name(owner_name: str | None, face_name: str) -> str:
    """Describe a face with its owner when it has one."""
    return face_name if owner_name is None else f"{owner_name} › {face_name}"


def unique_photo_names(names):
    """Keep one assignment per photo point in the operator's original order."""
    return tuple(dict.fromkeys(names))


def validate_pick_indices(scan, region):
    """Require a one-dimensional sequence of nonnegative integer vertex indices."""
    if region.ndim != 1 or (region.size and (not np.issubdtype(region.dtype, np.integer) or region.min() < 0)):
        raise ValueError(f"{scan}: a pick's region is vertex numbers (non-negative integers)")


@dataclass(frozen=True)
class PickAttachment:
    """The saved identity and point count of a Pick region."""

    file: str
    n: int
    sha256: str | None


@dataclass(frozen=True)
class SourceIdentity:
    """A Mark plane, an assigned Pick in a scan, or one photo point."""

    kind: str
    scan: str | None = None
    plane_id: int | None = None
    photo: str | None = None

    @classmethod
    def attached(cls, source):
        """Identify the original source attached to a face."""
        return cls(source.kind, source.scan, source.plane_id)

    @classmethod
    def photo_point(cls, name):
        """Identify one independently selectable photogrammetry point."""
        return cls("photo", photo=name)

    def index_in(self, sources):
        """Locate this input in the current assignments, if it is still there."""
        return next((index for index, source in enumerate(sources) if self.attached(source) == self), None)

    @property
    def mark_key(self):
        """Return the key used to leave a Mark plane out of this face."""
        return (self.scan, self.plane_id) if self.kind == "mark" else None


@dataclass(frozen=True)
class Source:
    """Locate a full or clipped Mark plane or the saved vertices of a Pick."""

    kind: str
    scan: str
    plane_id: int | None = None
    region: np.ndarray | None = field(default=None, compare=False, repr=False)
    refs: tuple = ()  # ((phase, plane, fingerprint), …)
    plane: str | None = None
    fingerprint: str = ""  # the saved Mark plane fingerprint
    attachment: PickAttachment | None = field(default=None, compare=False, repr=False)
    excluded_stickers: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in ("mark", "pick"):
            raise ValueError(f"a source is a Mark plane or a pick, not {self.kind!r}")
        if self.kind == "mark" and self.plane_id is None:
            raise ValueError(f"{self.scan}: a Mark plane needs its ID")
        if self.kind == "pick" and self.region is None and self.attachment is None and not self.refs:
            raise ValueError(f"{self.scan}: a pick needs its region (vertex numbers) or a saved group it refers to")
        object.__setattr__(self, "refs", tuple((str(phase), str(plane), str(digest))
                                               for phase, plane, digest in self.refs))
        if self.region is not None:
            points = np.asarray(self.region)
            validate_pick_indices(self.scan, points)
            object.__setattr__(self, "region", np.unique(points.astype(np.int64)))

    @property
    def mark_key(self) -> tuple | None:
        """Identify the saved Mark plane referred to by this source."""
        return (self.scan, self.plane_id) if self.kind == "mark" else None

    @property
    def point_count(self) -> int | None:
        """Return the saved point count without loading a Pick attachment."""
        if self.region is not None:
            return len(self.region)
        return self.attachment.n if self.attachment is not None else None

    def label(self) -> str:
        """Describe the scan and the measurement assigned from it."""
        if self.kind == "mark":
            return f"{self.scan}: Mark plane {self.plane or f'p{self.plane_id}'}"
        count = self.point_count
        parts = [f"{count:,} points"] if count is not None else []
        parts += [f"{phase} {plane}" for phase, plane, _digest in self.refs]
        return f"{self.scan}: P (" + " + ".join(parts) + ")"


@dataclass
class Face:
    """An identified face and the observations assigned to it."""

    id: str
    name: str
    direction: str | None = None
    photo: tuple = ()  # the photogrammetry points' names on it
    sources: list = field(default_factory=list)  # saved picks and explicitly assigned Mark planes
    made: dict = field(default_factory=dict)  # provenance for the face
    assumed_error_mm: float | None = None
    excluded_photo: tuple[str, ...] = ()
    decisions: FaceDecisions = field(default_factory=FaceDecisions)

    def __post_init__(self):
        self.photo = unique_photo_names(self.photo)

    def picks(self, scan: str | None = None) -> list[Source]:
        """Return the attached Pick regions, optionally limited to a scan."""
        return [source for source in self.sources if source.kind == "pick" and (scan is None or source.scan == scan)]

    def append_scan_source(self, source):
        """Append a source, uniting Pick regions from the same scan."""
        previous = next(iter(self.picks(source.scan)), None) if source.kind == "pick" else None
        if previous is None:
            self.sources.append(source)
            return
        regions = [part.region for part in (previous, source) if part.region is not None]
        region = np.unique(np.concatenate(regions)) if regions else None
        refs = tuple(dict.fromkeys((*previous.refs, *source.refs)))
        self.sources[self.sources.index(previous)] = Source("pick", source.scan, region=region, refs=refs)


@dataclass
class Obj:
    """A named object holding its own faces."""

    id: str
    name: str
    symbol: str | None = None
    faces: list = field(default_factory=list)
