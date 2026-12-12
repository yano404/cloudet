"""Identify a measured source independently of its label or display order."""

from dataclasses import dataclass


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
