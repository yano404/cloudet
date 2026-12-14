"""Guard plane and object readers when their Mark records need conversion."""

import re
from pathlib import Path

from cloudet.data.formats import OBJECTS, load_payload
from cloudet.data.layout import SCANS_SUBDIR
from cloudet.data.object_face_records import face_source_records, stored_object_faces
from cloudet.data.operations.catalogue_records import objects_path
from cloudet.data.osfiles import glob_files, list_dir


_RECORD = re.compile(r"group_(\d{3,})\.json")
CONVERSION_REQUIRED = "Run cloudet convert-project on this project to open its saved Mark planes."


def previous_mark_record_number(path):
    """Return the group number of a record belonging to the previous Mark layout."""
    match = _RECORD.fullmatch(path.name)
    return None if match is None else int(match[1])


def previous_group_record_paths(folder):
    """List the previous layout's group records and interrupted saves."""
    yield from (path for path in glob_files(folder, "group_*.json") if previous_mark_record_number(path) is not None)
    yield from glob_files(folder, "group_*_s*.json.tmp")


def previous_mark_folders(scan):
    """Find the active group folders, including files left by an interrupted save."""
    return tuple(folder for name in ("groups", ".groups-old")
                 if next(previous_group_record_paths(folder := Path(scan) / name), None) is not None)


class MarkConversionRequired(ValueError):
    """The requested Mark record still uses the previous file layout."""


def old_mark_work(root, *, scan=None):
    """Detect unconverted Mark records in a whole project or in one scan."""
    root = Path(root)
    if scan is None:
        scan_folders = root / SCANS_SUBDIR
        folders = (root, *list_dir(scan_folders)) if scan_folders.is_dir() else (root,)
    else:
        folders = (Path(scan),)
    return any(previous_mark_folders(folder) for folder in folders)


def _has_previous_object_sources(root):
    try:
        document = load_payload(objects_path(root), OBJECTS)
        return any((source.get("kind") == "mark" and "group_id" in source and "plane_id" not in source)
                   or any("group" in reference and "plane" not in reference for reference in source.get("refs") or ())
                   for face in stored_object_faces(document) for source in face_source_records(face))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        # The Objects reader reports unreadable data in its own view.
        return False


def require_mark_planes(root, *, scan=None):
    """Distinguish a project needing conversion from one with no marked planes."""
    if old_mark_work(root, scan=scan):
        raise MarkConversionRequired(CONVERSION_REQUIRED)
    if scan is None and _has_previous_object_sources(root):
        raise MarkConversionRequired(
            "The object assignments refer to old Groups. Restore the Objects file that matches these planes, "
            "or run cloudet convert-project on the original project with its Groups."
        )
