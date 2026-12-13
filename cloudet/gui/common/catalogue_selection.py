"""Translate catalogue row data to the project's typed selection."""

from cloudet.gui.project_selection import FaceInputKey, FaceKey, MarkerKey, ObjectKey, PhotoPointKey, ReferenceConeKey


CATALOGUE_TYPES = (ObjectKey, FaceKey, FaceInputKey, PhotoPointKey, ReferenceConeKey, MarkerKey)
MEASURE_TYPES = (ObjectKey, FaceKey, FaceInputKey)


def decode_catalogue_row(data):
    """Read a stable key from Register's catalogue row data."""
    if not data:
        return None
    kind, *identity = data
    match kind:
        case "object":
            return ObjectKey(*identity)
        case "face":
            return FaceKey(*identity)
        case "source" | "photogrammetry":
            return FaceInputKey(*identity)
        case "photo" | "unassigned photo":
            return PhotoPointKey(identity[0] if identity else None)
        case "cones" | "cone" | "cone_obs":
            return ReferenceConeKey(*identity)
        case "obs":
            scan, marker = identity
            return MarkerKey(marker, scan=scan)
        case "sticker":
            face, marker = identity
            return MarkerKey(marker, face=face)
    return None


def catalogue_row_key(key):
    """Find the Qt row data for a stable catalogue selection key."""
    match key:
        case ObjectKey(identity):
            return "object", identity
        case FaceKey(identity):
            return "face", identity
        case FaceInputKey(face, None):
            return "photogrammetry", face
        case FaceInputKey(face, source):
            return "source", face, source
        case PhotoPointKey(None):
            return "unassigned photo",
        case PhotoPointKey(name):
            return "photo", name
        case ReferenceConeKey(None, _):
            return "cones",
        case ReferenceConeKey(name, None):
            return "cone", name
        case ReferenceConeKey(name, scan):
            return "cone_obs", name, scan
        case MarkerKey(name, scan, None):
            return "obs", scan, name
        case MarkerKey(name, _, face):
            return "sticker", face, name
    return None
