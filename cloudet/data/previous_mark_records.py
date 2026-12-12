"""Recognize previous Mark records and load them only during conversion."""

from dataclasses import dataclass
from pathlib import Path
import re

from cloudet.data.formats import GROUP, OBJECTS, load_payload
from cloudet.data.layout import SCANS_SUBDIR
from cloudet.data.object_face_records import face_source_records, stored_object_faces
from cloudet.data.object_storage import objects_path
from cloudet.data.osfiles import glob_files, list_dir
from cloudet.data.schema import migrate_group_doc


_RECORD = re.compile(r"group_(\d{3,})\.json")
MARK_CONVERSION_INDEX = "mark_plane_conversion.json"
CONVERSION_REQUIRED = "Run cloudet convert-project on this project to open its saved Mark planes."


@dataclass(frozen=True)
class PreviousMarkRecord:
    """A group document and the attachments the document owns."""

    gid: int
    doc: dict
    source: Path
    ply: Path | None
    indices: Path | None
    inliers: dict


def _has_records(folder):
    return (any(_RECORD.fullmatch(path.name) for path in glob_files(folder, "group_*.json"))
            or next(glob_files(folder, "group_*_s*.json.tmp"), None) is not None)


def previous_mark_folders(scan):
    """Find the active group folders, including files left by an interrupted save."""
    return tuple(folder for name in ("groups", ".groups-old") if _has_records(folder := Path(scan) / name))


def previous_mark_records(scan):
    """Read the saved records without repairing or removing the original files."""
    folders = previous_mark_folders(scan)
    if not folders:
        return ()
    folder = folders[0]
    documents = sorted(path for path in glob_files(folder, "group_*.json") if _RECORD.fullmatch(path.name))
    _require_committed(folder, documents)
    return tuple(_record(path) for path in documents)


def is_previous_mark_record(path):
    """Recognize the file name of an old Mark group."""
    return _RECORD.fullmatch(path.name) is not None


def previous_mark_attachments(path):
    """Find the point files to preserve with an old record."""
    group = _record(path)
    return [path for path in (group.ply, group.indices, *group.inliers.values()) if path is not None]


def _require_committed(folder, documents):
    stems = {path.stem for path in documents}
    for pending in glob_files(folder, "group_*_s*.json.tmp"):
        stem = pending.name.rsplit("_s", 1)[0]
        if stem not in stems:
            raise ValueError(f"{pending.name}: finish recovering the previous Mark save before conversion.")


def _record(path):
    owner = path.stem
    gid = int(_RECORD.fullmatch(path.name)[1])
    document = migrate_group_doc(load_payload(path, GROUP))
    if int(document.get("group_id", gid)) != gid:
        raise ValueError(f"{path.name}: the group number does not match its record.")
    ply = _attachment(path, document, "ply_file", f"{owner}.ply")
    indices = _attachment(path, document, "indices_file", f"{owner}_indices.npy")
    inliers = {}
    fit = document.get("fit") or {}
    for kind, prefix, key in (("planes", "p", "plane_index"), ("circles", "cir", "circle_index")):
        for fallback, geometry in enumerate(fit.get(kind) or ()):
            index = int(geometry.get(key, fallback))
            source = _attachment(path, geometry, "inlier_indices_file", f"{owner}_{prefix}{index}_indices.npy")
            if source is not None:
                entry = (kind, index)
                if entry in inliers:
                    raise ValueError(f"{path.name}: several geometries have index {index}.")
                inliers[entry] = source
    return PreviousMarkRecord(gid, document, path, ply, indices, inliers)


def _attachment(record, document, key, fallback):
    name = document.get(key)
    if name is None and key not in document and (record.parent / fallback).is_file():
        name = fallback
    if name is None:
        return None
    if not isinstance(name, str) or Path(name).name != name or not name.startswith((record.stem + ".", record.stem + "_")):
        raise ValueError(f"{record.name}: invalid attachment name {name!r}.")
    path = record.parent / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{record.name}: attachment {name} is missing or points elsewhere.")
    return path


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
