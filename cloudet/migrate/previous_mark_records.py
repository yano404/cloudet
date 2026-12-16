"""Recognize previous Mark records and load them only during conversion."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from cloudet.core.plane import Plane
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.formats import GROUP
from cloudet.data.osfiles import glob_files
from cloudet.data.records import record_backup_paths
from cloudet.data.mark_planes.availability import previous_mark_folders, previous_mark_record_number
from cloudet.migrate.geometry_records import migrate_plane_record
from cloudet.migrate.record_conversion import load_conversion_payload


MARK_CONVERSION_INDEX = "mark_plane_conversion.json"


@dataclass(frozen=True)
class PreviousMarkRecord:
    """A group document and the attachments the document owns."""

    gid: int
    doc: dict
    source: Path
    ply: Path | None
    indices: Path | None
    inliers: dict


def previous_mark_records(scan, *, project=None):
    """Read the saved records without repairing or removing the original files."""
    folders = previous_mark_folders(scan)
    if not folders:
        return ()
    folder = folders[0]
    documents = sorted(path for path in glob_files(folder, "group_*.json") if previous_mark_record_number(path) is not None)
    _require_committed(folder, documents)
    root = scan if project is None else project
    return tuple(_read_group(path, root) for path in documents)


def previous_mark_attachments(path):
    """Find the point files to preserve with an old record."""
    group = _record(path)
    return [path for path in (group.ply, group.indices, *group.inliers.values()) if path is not None]


def equivalent_group_version(path, expected):
    """Recognize an assignment's original group after a format-only change."""
    contents = read_bytes(path)
    if expected == content_digest(contents):
        return True
    for backup in record_backup_paths(path):
        if backup.is_symlink() or not backup.is_file():
            continue
        original = read_bytes(backup)
        if expected != content_digest(original):
            continue
        current = migrate_group_doc(load_conversion_payload(path, GROUP, contents=contents))
        before = migrate_group_doc(load_conversion_payload(backup, GROUP, contents=original))
        return current == before
    return False


def _require_committed(folder, documents):
    stems = {path.stem for path in documents}
    for pending in glob_files(folder, "group_*_s*.json.tmp"):
        stem = pending.name.rsplit("_s", 1)[0]
        if stem not in stems:
            raise ValueError(f"{pending.name}: finish recovering the previous Mark save before conversion.")


def _read_group(path, root):
    try:
        return _record(path)
    except (OSError, TypeError, ValueError) as error:
        reason = str(error).removeprefix(f"{path.name}: ")
        raise ValueError(f"{path.relative_to(root)}: {reason}") from error


def _record(path):
    owner = path.stem
    gid = previous_mark_record_number(path)
    document = migrate_group_doc(load_conversion_payload(path, GROUP))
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


def migrate_group_doc(doc: dict) -> dict:
    """Normalize stored plane coefficients and drop retired cylinder fits."""
    out = deepcopy(doc)
    fit = out.get("fit")
    if isinstance(fit, dict):
        fit_out = dict(fit)
        planes = fit_out.get("planes")
        if isinstance(planes, list):
            fit_out["planes"] = [
                migrate_plane_record(p) if isinstance(p, dict) else p for p in planes
            ]
        fit_out.pop("cylinders", None)
        circles = fit_out.get("circles")
        if isinstance(circles, list):
            fit_out["circles"] = [dict(circle) if isinstance(circle, dict) else circle for circle in circles]
        # Legacy single-plane abcd on fit itself.
        if "abcd" in fit_out:
            plane = Plane.from_array(fit_out.pop("abcd"))
            fit_out["normal"] = plane.normal.tolist()
            fit_out["d"] = float(plane.d)
        out["fit"] = fit_out
    return out


def group_doc_needs_migrate(doc: dict) -> bool:
    """Find plane coefficients stored in the combined four-value form."""
    fit = doc.get("fit")
    if not isinstance(fit, dict):
        return False
    if "abcd" in fit:
        return True
    planes = fit.get("planes")
    if isinstance(planes, list):
        for p in planes:
            if isinstance(p, dict) and "abcd" in p:
                return True
    return False
