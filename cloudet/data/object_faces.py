"""Named object faces and the scan regions or Mark planes that define them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Source:
    """Locate a Mark plane or the saved vertex indices for one scan of a face."""

    kind: str
    scan: str
    group_id: int | None = None
    plane_index: int = 0
    region: np.ndarray | None = field(default=None, compare=False, repr=False)
    refs: tuple = ()  # ((phase, group, plane_index, fingerprint), …)
    group: str | None = None  # a Mark face's group name when it was found (shown; the id is what is kept)
    fingerprint: str = ""  # the saved Mark plane fingerprint

    def __post_init__(self):
        if self.kind not in ("mark", "pick"):
            raise ValueError(f"a source is a Mark face or a pick, not {self.kind!r}")
        if self.kind == "mark" and self.group_id is None:
            raise ValueError(f"{self.scan}: a Mark face needs its group id")
        if self.kind == "pick" and self.region is None and not self.refs:
            raise ValueError(f"{self.scan}: a pick needs its region (vertex numbers) or a saved group it refers to")
        object.__setattr__(self, "refs", tuple((str(a), str(b), int(c), str(d)) for a, b, c, d in self.refs))
        if self.region is not None:
            r = np.asarray(self.region)
            if r.ndim != 1 or (r.size and (not np.issubdtype(r.dtype, np.integer) or r.min() < 0)):
                raise ValueError(f"{self.scan}: a pick's region is vertex numbers (non-negative integers)")
            object.__setattr__(self, "region", np.unique(r.astype(np.int64)))

    @property
    def mark_key(self) -> tuple | None:
        return (self.scan, self.group_id, self.plane_index) if self.kind == "mark" else None

    def label(self) -> str:
        if self.kind == "mark":
            g = self.group or f"group {self.group_id}"
            return f"{self.scan}: Mark {g}" + (f" p{self.plane_index}" if self.plane_index else "")
        parts = [f"{len(self.region):,} points"] if self.region is not None else []
        parts += [f"{ph} {g} p{k}" for ph, g, k, _fp in self.refs]
        return f"{self.scan}: P (" + " + ".join(parts) + ")"


@dataclass
class Face:
    """An identified face and the observations assigned to it."""

    id: str
    name: str
    direction: str | None = None
    photo: tuple = ()  # the photogrammetry points' names on it
    sources: list = field(default_factory=list)  # saved picks and explicitly assigned Mark faces
    made: dict = field(default_factory=dict)  # provenance for the face
    assumed_error_mm: float | None = None
    excluded_photo: tuple[str, ...] = ()

    def picks(self, scan: str | None = None) -> list[Source]:
        return [s for s in self.sources if s.kind == "pick" and (scan is None or s.scan == scan)]


@dataclass
class Obj:
    """A named object holding its own faces."""

    id: str
    name: str
    symbol: str | None = None
    faces: list = field(default_factory=list)
