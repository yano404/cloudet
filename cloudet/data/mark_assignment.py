"""Resolve the saved assignments of Mark planes to object faces."""

from dataclasses import dataclass, field
from collections import defaultdict

from cloudet.data.objects import Objects
from cloudet.data.object_faces import Source


@dataclass(frozen=True)
class MarkPlane:
    """A marked plane and what is known of its stickers: ``circles`` found on it, ``markers`` the
    sticker names those circles carry in markers.json, ``photo`` the photogrammetry names matched to them."""

    scan: str
    plane_id: int
    plane: str = ""
    circles: int = 0
    markers: tuple = ()
    photo: tuple = ()
    circle_indices: tuple[int, ...] = ()
    fingerprint: str = ""

    @property
    def key(self):
        return self.scan, self.plane_id


@dataclass
class MarkAssignment:
    given: dict = field(default_factory=dict)  # (scan, plane_id) -> face id
    not_given: list = field(default_factory=list)  # (MarkPlane, reason)
    warnings: list = field(default_factory=list)  # Mark planes pointing to two or more faces


def assign_mark_planes(objs: Objects, marks: list[MarkPlane]) -> MarkAssignment:
    """Use saved Mark assignments for the planes currently in the project."""
    named = {s.mark_key: f.id for _o, f in objs.faces() for s in f.sources if s.kind == "mark"}
    return MarkAssignment(given={m.key: named[m.key] for m in marks if m.key in named},
                          not_given=[(m, "no face selected") for m in marks if m.key not in named])


def mark_sources(objs: Objects, marks: list[MarkPlane], a: MarkAssignment) -> dict:
    """face id -> its Mark sources (as the face's LLP of each scan)."""
    by_key = {m.key: m for m in marks}
    saved = {s.mark_key: s for _, f in objs.faces() for s in f.sources if s.kind == "mark"}
    out = {}
    for key, fid in sorted(a.given.items()):
        m = by_key[key]
        out.setdefault(fid, []).append(saved.get(key) or Source("mark", m.scan, m.plane_id, plane=m.plane or None))
    return out


def mark_links(objects, marks):
    """Link only Mark planes whose paired stickers all name the same assigned face."""
    owners = {name: face.id for _, face in objects.faces() for name in face.photo if name not in face.excluded_photo}
    manual = {source.mark_key for _, face in objects.faces() for source in face.sources if source.kind == "mark"}
    refused = {face.id: set(face.decisions.excluded_marks) for _, face in objects.faces()}
    by_face, ambiguous = defaultdict(list), []
    for mark in marks:
        if mark.key in manual:
            continue
        matching = {owners[name] for name in mark.photo if name in owners}
        if len(matching) == 1:
            face = next(iter(matching))
            if mark.key not in refused[face]:
                by_face[face].append(mark)
        elif len(matching) > 1:
            ambiguous.append(f"{mark.scan} › {mark.plane} has paired stickers on {len(matching)} faces.")
    return by_face, tuple(ambiguous)
