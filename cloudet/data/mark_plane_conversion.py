"""Partition the stored fits and marker attachments from older Mark records."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import copy_atomic, file_digest, project_writer
from cloudet.data.formats import MARKERS, MARK_PLANE, MARK_PLANE_CONVERSION, OBJECTS, load_payload, store_payload
from cloudet.data.layout import SCANS_SUBDIR, scan_dir
from cloudet.data.mark_planes.paths import file_name, plane_record_name, planes_dir
from cloudet.data.markers import markers_path
from cloudet.data.object_face_records import split_face_records
from cloudet.data.object_storage import objects_path
from cloudet.data.osfiles import glob_files, list_dir
from cloudet.data.previous_mark_records import has_previous_mark_records, previous_mark_records
from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.data.scans import load_scans


_MAPPING = "mark_plane_conversion.json"
_BACKUP = ".before-mark-plane-conversion"
_FIRST_GENERATION = 1  # First published set of attachments belonging to each plane.


@dataclass(frozen=True)
class PlaneConversion:
    """A destination plane and the files it will inherit from its old group."""

    plane_id: int
    old_group_id: int
    old_fit_index: int
    old_name: str
    data: dict
    old_record: Path
    points: Path | None
    indices: Path | None
    inliers: Path | None
    circle_inliers: dict[int, Path]

    @property
    def name(self):
        """Use the plane number as the initial visible name."""
        return f"p{self.plane_id}"


def partition_fitted_groups(groups):
    """Number the first fits in group order, then the additional fits."""
    prepared, additional = [], []
    for group in sorted(groups, key=lambda stored: stored.gid):
        fits, circles = _partition(group.doc.get("fit") or {})
        ordered = sorted(fits)
        first, *remaining = ordered
        prepared.append((group, first, fits[first], circles[first]))
        additional.extend((group, index, fits[index], circles[index]) for index in remaining)
    return tuple(_converted(number, *entry) for number, entry in enumerate((*prepared, *additional)))


def _partition(fit):
    fits = {}
    for fallback, entry in enumerate(fit.get("planes") or ()):
        index = int(entry.get("plane_index", fallback))
        if index in fits:
            raise ValueError(f"Two saved fits use index {index}.")
        fits[index] = {key: value for key, value in entry.items()
                       if key not in {"plane_index", "source_plane_index", "inlier_indices_file"}}
    if not fits:
        geometry = {key: value for key, value in fit.items() if key not in {"planes", "circles"}}
        fits[0] = geometry if "normal" in geometry and "d" in geometry else None
    circles = {index: [] for index in fits}
    first = min(fits)
    for fallback, circle in enumerate(fit.get("circles") or ()):
        support = int(circle.get("support_plane_index", first))
        if support not in fits:
            raise ValueError(f"A saved marker refers to a missing fit ({support}).")
        marker = {key: value for key, value in circle.items()
                  if key not in {"support_plane_index", "inlier_indices_file"}}
        marker.setdefault("circle_index", fallback)
        circles[support].append(marker)
    return fits, circles


def _converted(number, group, index, geometry, circles):
    data = {key: value for key, value in group.doc.items()
            if key not in {"group_id", "name", "fit", "ply_file", "indices_file", "files", "version"}}
    data.update(plane_id=number, name=f"p{number}", fit={"plane": geometry, "circles": circles})
    circle_inliers = {
        marker["circle_index"]: path
        for marker in circles
        if (path := group.inliers.get(("circles", marker["circle_index"]))) is not None
    }
    return PlaneConversion(
        number, group.gid, index, str(group.doc.get("name", f"G{group.gid}")),
        data, group.source, group.ply, group.indices, group.inliers.get(("planes", index)), circle_inliers,
    )


def old_mark_work(root) -> bool:
    """Say whether this project still needs its saved Groups converted."""
    root = Path(root)
    if (root / _MAPPING).is_file():
        return False
    scans = root / SCANS_SUBDIR
    folders = (root, *list_dir(scans)) if scans.is_dir() else (root,)
    return any(has_previous_mark_records(folder) for folder in folders)


def convert_mark_planes(root):
    """Publish the new planes and update references while retaining the old files."""
    root = Path(root).resolve()
    with project_writer(root):
        recover_project_update(root)
        if not old_mark_work(root):
            return ()
        sources = _scan_conversions(root)
        planes = [_plan_plane(directory, row) for directory, rows in sources.values() for row in rows]
        mapping = tuple({"scan": scan, "group": row.old_name, "fit": row.old_fit_index, "plane": row.name}
                        for scan, (_, rows) in sources.items() for row in rows)
        _publish_conversion(root, sources, planes, mapping)
    return mapping


def _scan_conversions(root):
    scans = load_scans(root)
    folders = (("", root),) if scans is None else tuple((scan.id, scan_dir(root, scan.id)) for scan in scans.scans)
    sources = {}
    for scan, directory in folders:
        records = previous_mark_records(directory)
        if records:
            destination = planes_dir(directory)
            if next(glob_files(destination, "plane_*.json"), None) is not None:
                raise ValueError(f"{scan}: saved planes already exist. Conversion was not applied.")
            sources[scan] = destination, partition_fitted_groups(records)
    return sources


def _plan_plane(directory, row):
    record = deepcopy(row.data)
    copies = {}

    def attach(source, role, circle=None):
        if source is None:
            return None
        destination = directory / file_name(row.plane_id, _FIRST_GENERATION, role, circle)
        copies[destination] = source
        return destination.name

    record["ply_file"] = attach(row.points, "ply")
    record["indices_file"] = attach(row.indices, "indices")
    record["files"] = 2
    if geometry := record["fit"]["plane"]:
        geometry["inlier_indices_file"] = attach(row.inliers, "plane")
    for marker in record["fit"]["circles"]:
        index = marker["circle_index"]
        marker["inlier_indices_file"] = attach(row.circle_inliers.get(index), "cir", index)
    return directory / plane_record_name(row.plane_id), record, copies


def _converted_references(root, sources):
    names, ids, markers = {}, {}, {}
    for scan, (directory, rows) in sources.items():
        for row in rows:
            names[scan, row.old_name, row.old_fit_index] = row.name
            ids[scan, row.old_group_id, row.old_fit_index] = row, directory / plane_record_name(row.plane_id)
            for marker in row.data["fit"]["circles"]:
                label = f"cir{marker['circle_index']}"
                markers[scan, f"{row.old_name}/{label}"] = row.plane_id, marker["circle_index"], f"{row.name}/{label}"
    paths = {}
    path = markers_path(root)
    if path.is_file():
        document = load_payload(path, MARKERS)
        for row in document.get("observations", ()):
            _move_marker_ref(row, markers)
        paths[path] = MARKERS, document
    path = objects_path(root)
    if path.is_file():
        document = load_payload(path, OBJECTS)
        for face in _object_faces(document):
            for source in face.get("sources", ()):
                _move_source(source, ids, names)
        paths[path] = OBJECTS, document
    return paths


def _move_marker_ref(row, markers):
    if row.get("class") != "sticker":
        return
    for field in ("source", "note"):
        value = row.get(field)
        if not isinstance(value, str):
            continue
        label, separator, comment = value.partition(";")
        match = markers.get((row.get("scan"), label))
        if match is not None:
            row["plane_id"], row["circle_index"], label = match
            row[field] = label + separator + comment


def _object_faces(document):
    for owner in document.get("objects", ()):
        yield from owner.get("faces", ())
    yield from document.get("unassigned", ())
    yield from split_face_records(document.get("edits", ()))


def _move_source(source, ids, names):
    scan = source["scan"]
    if source.get("kind") == "mark" and "group_id" in source:
        key = scan, int(source.pop("group_id")), int(source.pop("plane_index", 0))
        if key not in ids:
            raise ValueError(f"{scan}: an object refers to a missing Mark fit ({key[1:]!r}).")
        row, new_record = ids[key]
        source.pop("group", None)
        source.update(plane_id=row.plane_id, plane=row.name)
        if source.get("fingerprint") and source["fingerprint"] == file_digest(row.old_record):
            source["fingerprint"] = file_digest(new_record)
    for reference in source.get("refs", ()):
        name = str(reference.pop("group"))
        index = int(reference.pop("plane_index", 0))
        key = scan, name, index
        reference["plane"] = names.get(key, f"{name}/p{index}")


def _publish_conversion(root, sources, planes, mapping):
    attachments = {destination: source for _, _, copies in planes for destination, source in copies.items()}
    references = tuple(path for path in (markers_path(root), objects_path(root)) if path.is_file())
    backups = {root / _BACKUP / path.relative_to(root): path for path in references}
    mapping_path = root / _MAPPING
    new_files = (*attachments, *(path for path, _, _ in planes), *backups, mapping_path)
    for path in new_files:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path.name} already exists. Conversion was not applied.")
    destinations = (*new_files, *references)
    with project_update(root, destinations):
        for destination, source in {**attachments, **backups}.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy_atomic(source, destination)
        for path, record, _ in planes:
            path.parent.mkdir(parents=True, exist_ok=True)
            store_payload(path, MARK_PLANE, record, root=root)
        for path, (kind, document) in _converted_references(root, sources).items():
            store_payload(path, kind, document, root=root)
        store_payload(mapping_path, MARK_PLANE_CONVERSION, {"converted": list(mapping)}, root=root)
