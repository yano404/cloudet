"""Identify the selected part of Measure's object catalogue."""

from dataclasses import dataclass
from enum import Enum

from cloudet.data.object_faces import Face, Obj, qualified_face_name
from cloudet.gui.project_selection import FaceInputKey, FaceKey, ObjectKey
from cloudet.data.object_faces import SourceIdentity


class CatalogueRow(str, Enum):
    """The types of rows the object catalogue can select."""

    OBJECT = "object"
    UNASSIGNED = "unassigned"
    FACE = "face"
    SOURCE = "source"
    PHOTOGRAMMETRY = "photogrammetry"


@dataclass(frozen=True)
class CatalogueSelection:
    """One catalogue choice, resolved against a particular project input revision."""

    kind: CatalogueRow
    revision: int
    owner: Obj | None = None
    face: Face | None = None
    source: SourceIdentity | None = None

    @classmethod
    def resolve(cls, objects, key, revision):
        """Resolve a shared key against the objects this page is displaying."""
        try:
            match key:
                case ObjectKey(None):
                    return cls(CatalogueRow.UNASSIGNED, revision)
                case ObjectKey(identity):
                    return cls(CatalogueRow.OBJECT, revision, owner=objects.object(identity))
                case FaceKey(identity):
                    return cls(CatalogueRow.FACE, revision, objects.owner(identity), objects.face(identity))
                case FaceInputKey(identity, source):
                    kind = CatalogueRow.SOURCE if source is not None else CatalogueRow.PHOTOGRAMMETRY
                    return cls(kind, revision, objects.owner(identity), objects.face(identity), source)
        except KeyError:
            return None
        return None

    @property
    def face_id(self):
        """Return the selected face's identity, including for its child rows."""
        return self.face.id if self.face is not None else None

    @property
    def face_title(self):
        """Describe the face in its object, if one owns it."""
        if self.face is None:
            return ""
        return qualified_face_name(None if self.owner is None else self.owner.name, self.face.name)
