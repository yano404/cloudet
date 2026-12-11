"""Resolve the saved assignments of Mark planes to object faces."""

from dataclasses import dataclass, field

from cloudet.data.objects import Objects
from cloudet.data.object_faces import Source


@dataclass(frozen=True)
class MarkFace:
    """A Register group's plane and what is known of its stickers: ``circles`` found on it, ``markers`` the
    sticker names those circles carry in markers.json, ``photo`` the photogrammetry names matched to them."""

    scan: str
    group_id: int
    plane_index: int = 0
    group: str = ""
    circles: int = 0
    markers: tuple = ()
    photo: tuple = ()
    circle_indices: tuple[int, ...] = ()
    fingerprint: str = ""

    @property
    def key(self):
        return self.scan, self.group_id, self.plane_index


@dataclass
class MarkAssignment:
    given: dict = field(default_factory=dict)  # (scan, group_id, plane_index) -> face id
    not_given: list = field(default_factory=list)  # (MarkFace, reason)
    warnings: list = field(default_factory=list)  # Mark faces pointing to two or more faces


def assign_mark_faces(objs: Objects, marks: list[MarkFace]) -> MarkAssignment:
    """Use saved Mark assignments for the planes currently in the project."""
    named = {s.mark_key: f.id for _o, f in objs.faces() for s in f.sources if s.kind == "mark"}
    return MarkAssignment(given={m.key: named[m.key] for m in marks if m.key in named},
                          not_given=[(m, "no face selected") for m in marks if m.key not in named])


def mark_sources(objs: Objects, marks: list[MarkFace], a: MarkAssignment) -> dict:
    """face id -> its Mark sources (as the face's LLP of each scan)."""
    by_key = {m.key: m for m in marks}
    saved = {s.mark_key: s for _, f in objs.faces() for s in f.sources if s.kind == "mark"}
    out = {}
    for key, fid in sorted(a.given.items()):
        m = by_key[key]
        out.setdefault(fid, []).append(saved.get(key) or Source("mark", m.scan, m.group_id, m.plane_index,
                                                                group=m.group or None))
    return out
