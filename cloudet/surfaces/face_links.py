"""Assign planes and photo points using the stickers they share."""

from collections import defaultdict
from dataclasses import dataclass

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.markers import load_markers
from cloudet.data.object_faces import Source
from cloudet.data.operations.catalogue_marks import MarkLink
from cloudet.data.photo_matches import current_matches, load_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.settings import load_settings
from cloudet.data.mark_assignment import assign_mark_planes, mark_links
from cloudet.surfaces.mark_surfaces import read_mark_surfaces


def sticker_faces(objects, marks, links, pairs):
    """Find every face claiming a sticker through a linked plane or its photo point."""
    excluded = {source.mark_key: set(source.excluded_stickers) for _, face in objects.faces()
                for source in face.sources if source.mark_key is not None}
    faces = defaultdict(set)
    for mark in marks:
        if mark.key in links:
            for name in set(mark.markers) - excluded.get(mark.key, set()):
                faces[name].add(links[mark.key])
    for marker, photo in pairs.items():
        if (face := objects.face_of_photo(photo)) is not None:
            faces[marker].add(face.id)
    return faces


@dataclass(frozen=True)
class FaceLinks:
    """The candidate planes and pairs read under the catalogue edit's lock."""

    marks: tuple
    pairs: dict
    photos: frozenset

    @classmethod
    def read(cls, root):
        """Read the Mark, sticker and paired photo records for the catalogue."""
        markers = load_markers(root)
        photos = load_photogrammetry(root)
        matches = current_matches(load_matches(root), photos, markers)
        pairs = {pair.marker: pair.photo for pair in matches.used_pairs()} if matches is not None else {}
        rules = load_settings(root).rules
        marks = tuple(surface.mark for surface in read_mark_surfaces(root, markers, matches, rules))
        return cls(marks, pairs, frozenset(point.name for point in photos.points) if photos else frozenset())

    def attach(self, objects, key, face_id, notices):
        """Link the indicated plane and add its unclaimed paired photo points."""
        link = self.confirmed_link(objects, key, face_id, notices)
        if link is not None:
            link.attach_mark_link(objects, face_id, edit_by="hand")

    def confirmed_link(self, objects, key, face_id, notices):
        """Resolve the source and paired photos eligible to join the chosen face."""
        mark = next((mark for mark in self.marks if mark.key == key), None)
        if mark is None:
            raise CalculationRefused("The Mark plane is no longer available. Choose it again.")
        return self._link(objects, mark, face_id, automatic=False, notices=notices)

    def attach_for_photos(self, objects, names, face_id, notices, *, at=None):
        """Add the planes that can be attributed to photos on a newly made face."""
        for link in self.eligible_photo_links(objects, names, face_id, notices):
            link.attach_mark_link(objects, face_id, edit_by="paired sticker", at=at)

    def eligible_photo_links(self, objects, names, face_id, notices):
        """Offer each link against the catalogue after the preceding accepted links."""
        names = set(names)
        for mark in self.marks:
            if names.intersection(mark.photo):
                link = self._link(objects, mark, face_id, automatic=True, notices=notices)
                if link is not None:
                    yield link

    def _link(self, objects, mark, face_id, *, automatic, notices):
        explicit = assign_mark_planes(objects, self.marks).given
        old = explicit.get(mark.key)
        if old is not None and old != face_id:
            notices.append(f"{mark.plane}: already linked to {_title(objects, old)}.")
            return
        if automatic and any(mark.key in other.decisions.excluded_marks for _, other in objects.faces()):
            notices.append(f"{mark.plane}: a manual decision keeps it unlinked.")
            return
        inferred, _ = mark_links(objects, self.marks)
        links = {plane.key: target for target, values in inferred.items() for plane in values}
        links.update(explicit)
        links.pop(mark.key, None)
        ownership = sticker_faces(objects, self.marks, links, self.pairs)
        conflicts = {name: ownership[name] - {face_id} for name in mark.markers if ownership[name] - {face_id}}
        if automatic and conflicts:
            for name, owners in conflicts.items():
                notices.append(_sticker_conflict(objects, name, owners))
            return
        source = Source("mark", mark.scan, mark.plane_id, plane=mark.plane,
                        fingerprint=mark.fingerprint, excluded_stickers=tuple(sorted(conflicts)))
        photos = []
        for name in mark.markers:
            if name in conflicts:
                notices.append(_sticker_conflict(objects, name, conflicts[name]))
                continue
            photo = self.pairs.get(name)
            if photo in self.photos and objects.face_of_photo(photo) is None:
                photos.append(photo)
        return MarkLink(source, tuple(dict.fromkeys(photos)))


def _title(objects, face_id):
    face, owner = objects.face(face_id), objects.owner(face_id)
    return f"{owner.name} › {face.name}" if owner is not None else face.name


def _sticker_conflict(objects, sticker, owners):
    titles = ", ".join(sorted(_title(objects, owner) for owner in owners))
    return f"{sticker} kept on {titles}."
