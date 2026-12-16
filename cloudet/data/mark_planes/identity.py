"""Identify a saved Mark plane by its scan and stable plane number."""


def mark_plane_key(scan, plane_id):
    """Return the key for the plane, independently of its name or placement."""
    return scan, plane_id


class MarkPlaneReference:
    """Read a stable key from a plane description."""

    scan: str
    plane_id: int

    @property
    def key(self) -> tuple[str, int]:
        """Identify the stored plane."""
        return mark_plane_key(self.scan, self.plane_id)
