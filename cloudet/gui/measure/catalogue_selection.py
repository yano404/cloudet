"""Identify the selected part of Measure's object catalogue."""

from dataclasses import dataclass
from enum import Enum

from cloudet.data.object_faces import Face, Obj
from cloudet.measure.source_identity import SourceIdentity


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
        """Resolve a Browser row to the object, face and original source it names."""
        if not key:
            return None
        kind = CatalogueRow(key[0])
        identity = key[1]
        if kind is CatalogueRow.OBJECT:
            if identity is None:
                return cls(CatalogueRow.UNASSIGNED, revision)
            return cls(kind, revision, owner=objects.object(identity))
        source = key[2] if kind is CatalogueRow.SOURCE else None
        return cls(kind, revision, objects.owner(identity), objects.face(identity), source)

    @property
    def face_id(self):
        """Return the selected face's identity, including for its child rows."""
        return self.face.id if self.face is not None else None

    @property
    def face_title(self):
        """Describe the face in its object, if one owns it."""
        if self.face is None:
            return ""
        return f"{self.owner.name} › {self.face.name}" if self.owner is not None else self.face.name
