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
        """Identify the Mark plane by its scan and persistent plane ID."""
        return self.scan, self.plane_id


@dataclass
class MarkAssignment:
    given: dict = field(default_factory=dict)  # (scan, plane_id) -> face id
    not_given: list = field(default_factory=list)  # (MarkPlane, reason)
    warnings: list = field(default_factory=list)  # Mark planes pointing to two or more faces


def assign_mark_planes(objs: Objects, marks: list[MarkPlane]) -> MarkAssignment:
    """Use saved Mark assignments for the planes currently in the project."""
    assigned_faces = {source.mark_key: face.id for _object, face in objs.faces()
                      for source in face.sources if source.kind == "mark"}
    return MarkAssignment(
        given={mark.key: assigned_faces[mark.key] for mark in marks if mark.key in assigned_faces},
        not_given=[(mark, "no face selected") for mark in marks if mark.key not in assigned_faces],
    )


def mark_sources(objs: Objects, marks: list[MarkPlane], a: MarkAssignment) -> dict:
    """Group the Mark plane sources assigned to each object face."""
    marks_by_key = {mark.key: mark for mark in marks}
    saved_sources = {source.mark_key: source for _, face in objs.faces()
                     for source in face.sources if source.kind == "mark"}
    sources_by_face = {}
    for key, face_id in sorted(a.given.items()):
        mark = marks_by_key[key]
        source = saved_sources.get(key) or Source("mark", mark.scan, mark.plane_id, plane=mark.plane or None)
        sources_by_face.setdefault(face_id, []).append(source)
    return sources_by_face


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
