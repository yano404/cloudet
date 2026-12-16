"""Partition the stored fits and marker attachments from older Mark records."""

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import re

import numpy as np

from cloudet.core.multiplane import plane_region_rows
from cloudet.core.plyio import iter_ply_xyz, read_ply_count, read_ply_xyz_rows, write_ply_xyz
from cloudet.data.files import (
    copy_atomic, file_digest, project_reader, project_writer, read_bytes, write_atomic, write_json_atomic, write_npy_atomic,
)
from cloudet.data.formats import (
    MARKERS, MARK_PLANE, MARK_PLANE_CONVERSION, OBJECTS, encode_payload, load_payload, store_payload, validate_payload,
)
from cloudet.data.layout import SCANS_SUBDIR
from cloudet.data.mark_planes.paths import file_name, plane_record_name, planes_dir
from cloudet.data.marker_types import circle_key, marker_point
from cloudet.data.sticker_correspondence import StickerPoint, correspond_stickers
from cloudet.data.markers import markers_path
from cloudet.data.object_face_records import face_source_records, stored_object_faces
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.osfiles import glob_files, list_dir
from cloudet.data.mark_planes.availability import old_mark_work, previous_mark_folders, require_mark_planes
from cloudet.migrate.marker_records import migrate_markers_doc
from cloudet.migrate.previous_mark_records import MARK_CONVERSION_INDEX, equivalent_group_version, previous_mark_records
from cloudet.migrate.record_conversion import decode_conversion_record, load_conversion_payload, publish_conversion
from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.migrate.history_records import history_conversion_path, migrate_operation_history


_BACKUP = ".before-mark-plane-conversion"
_FIRST_GENERATION = 1  # First published set of attachments belonging to each plane.
_GROUP_NUMBER = re.compile(r"G[0-9]+")


@dataclass(frozen=True)
class PlaneConversion:
    """A destination plane and the files it will inherit from its old group."""

    plane_id: int
    old_group_id: int
    old_fit_index: int
    old_name: str
    previous_name: str
    data: dict
    old_record: Path
    points: Path | None
    indices: Path | None
    inliers: Path | None
    circle_inliers: dict[int, Path]
    split_points: bool

    @property
    def name(self):
        """Return the name written to the new plane record."""
        return self.data["name"]


def partition_fitted_groups(groups):
    """Number the first fits in group order, then the additional fits."""
    prepared, additional = [], []
    for group in sorted(groups, key=lambda stored: stored.gid):
        fits, circles = _partition(group.doc.get("fit") or {})
        ordered = sorted(fits)
        first, *remaining = ordered
        prepared.append((group, first, fits[first], circles[first], bool(remaining), True))
        additional.extend((group, index, fits[index], circles[index], True, False) for index in remaining)
    return _distinct_plane_names(_converted(number, *entry) for number, entry in enumerate((*prepared, *additional)))


def _distinct_plane_names(rows):
    result = []
    names = set()
    for row in rows:
        candidate = row.name
        number = 2
        while candidate in names:
            candidate = f"{row.name} ({number})"
            number += 1
        names.add(candidate)
        result.append(row if candidate == row.name else replace(row, data=dict(row.data, name=candidate)))
    return tuple(result)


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


def _converted(number, group, index, geometry, circles, split_points, first):
    default_name = f"G{group.gid}"
    old_name = str(group.doc.get("name", default_name))
    inherited = old_name if first else f"{old_name} p{index}"
    previous = f"p{number}" if old_name == default_name else inherited
    name = f"p{number}" if _GROUP_NUMBER.fullmatch(old_name) else inherited
    data = {key: value for key, value in group.doc.items()
            if key not in {"group_id", "name", "fit", "ply_file", "indices_file", "files", "version"}}
    data.update(plane_id=number, name=name, fit={"plane": geometry, "circles": circles})
    circle_inliers = {
        marker["circle_index"]: path
        for marker in circles
        if (path := group.inliers.get(("circles", marker["circle_index"]))) is not None
    }
    return PlaneConversion(
        number, group.gid, index, old_name, previous,
        data, group.source, group.ply, group.indices, group.inliers.get(("planes", index)), circle_inliers, split_points,
    )


def convert_mark_planes(root, *, dry_run=False):
    """Preview or publish Mark planes and their references, retaining the old files."""
    root = Path(root).resolve()
    access = project_reader if dry_run else project_writer
    with access(root):
        if not dry_run:
            recover_project_update(root)
        if not old_mark_work(root):
            require_mark_planes(root)
            return ()
        _require_catalogue_history(root)
        report = _conversion_report(root)
        sources, archives = _scan_conversions(root, report)
        mapping = tuple(entry for scan, (_, rows) in sources.items() for entry in _scan_mapping(scan, rows))
        if dry_run:
            return mapping
        if not sources:
            with project_update(root, (), move_folders=archives):
                pass
            return ()
        planes = [_plan_plane(directory, row) for directory, rows in sources.values() for row in rows]
        _publish_conversion(root, sources, planes, mapping, archives, report)
    return mapping


def _require_catalogue_history(root):
    path = objects_path(root)
    if not path.is_file():
        return
    record, _ = decode_conversion_record(OBJECTS, read_bytes(path), path)
    if operation_history_path(root).is_file() or any(entry["role"] == "operations" for entry in record["inputs"]):
        try:
            _check_catalogue_projection(root)
        except KeyError as error:
            raise ValueError("The saved object assignments cannot be verified before converting their Mark sources.") from error


def _check_catalogue_projection(root):
    """Verify the catalogue using the history that this migration will retain."""
    if history_conversion_path(root) is None:
        load_objects(root)
        return
    try:
        migrate_operation_history(root, dry_run=True)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot migrate the saved catalogue: {error}") from error


def _conversion_report(root):
    try:
        return load_payload(root / MARK_CONVERSION_INDEX, MARK_PLANE_CONVERSION)
    except FileNotFoundError:
        return {}


def _scan_mapping(scan, rows):
    return [{"scan": scan, "group": row.old_name, "fit": row.old_fit_index, "plane": row.name} for row in rows]


def _scan_conversions(root, report):
    scan_root = root / SCANS_SUBDIR
    directories = (root, *list_dir(scan_root)) if scan_root.is_dir() else (root,)
    sources, archives = {}, []
    for directory in directories:
        folders = previous_mark_folders(directory)
        records = previous_mark_records(directory, project=root)
        if not records:
            continue
        scan = "" if directory == root else directory.name
        destination = planes_dir(directory)
        rows = partition_fitted_groups(records)
        if next(glob_files(destination, "plane_*.json"), None) is None:
            if any(item["scan"] == scan for item in report.get("converted", ())) and _has_reference_backup(root):
                raise ValueError(f"{directory.name}: the previous conversion has no remaining planes to verify.")
            sources[scan] = destination, rows
        elif not _previous_conversion_matches(scan, destination, rows, report):
            raise ValueError(f"{directory.name}: the existing planes cannot verify every previous fit. "
                             "The old Groups are still in place.")
        archives.extend((folder, root / _BACKUP / folder.relative_to(root)) for folder in folders)
    return sources, tuple(archives)


def _has_reference_backup(root):
    return any((root / _BACKUP / path.relative_to(root)).is_file() for path in (markers_path(root), objects_path(root)))


def _previous_conversion_matches(scan, directory, rows, report):
    """Verify every old fit against both the report and its published plane."""
    recorded = [entry for entry in report.get("converted", ()) if entry["scan"] == scan]
    mapping = _scan_mapping(scan, rows)
    numbered = [dict(entry, plane=f"p{row.plane_id}") for entry, row in zip(mapping, rows)]
    prior = [dict(entry, plane=row.previous_name) for entry, row in zip(mapping, rows)]
    return recorded in (mapping, numbered, prior) and all(
        _matching_plane(directory, row, entry["plane"]) for row, entry in zip(rows, recorded, strict=True)
    )


def _matching_plane(directory, row, name):
    """Require the record and every attachment that the conversion would publish."""
    try:
        target, record, copied, generated = _plan_plane(directory, row)
        record["name"] = name
        expected = validate_payload(target, MARK_PLANE, encode_payload(MARK_PLANE, record))
        return (load_payload(target, MARK_PLANE) == expected
                and all(file_digest(source) == file_digest(destination) for destination, source in copied.items())
                and all(_generated_matches(destination, value) for destination, (_, value) in generated.items()))
    except (OSError, ValueError, EOFError):
        return False


def _generated_matches(path, expected):
    """Check the generated point rows or their original vertex numbers."""
    if path.suffix == ".npy":
        saved = np.load(path, mmap_mode="r", allow_pickle=False)
        return saved.dtype == expected.dtype and np.array_equal(saved, expected)
    return read_ply_count(path) == len(expected) and all(
        np.array_equal(points, expected[start:start + len(points)]) for start, points in iter_ply_xyz(path)
    )


def _write_point_region(path, points):
    return write_atomic(path, lambda stream: write_ply_xyz(stream, points))


def _plan_plane(directory, row):
    record = deepcopy(row.data)
    copies, generated = {}, {}

    def attach(source, role, circle=None):
        if source is None:
            return None
        destination = directory / file_name(row.plane_id, _FIRST_GENERATION, role, circle)
        copies[destination] = source
        return destination.name

    if row.split_points:
        points, indices = _fitted_region(row, record)
        for role, field, write, value in (("ply", "ply_file", _write_point_region, points),
                                          ("indices", "indices_file", write_npy_atomic, indices)):
            destination = directory / file_name(row.plane_id, _FIRST_GENERATION, role)
            generated[destination] = write, value
            record[field] = destination.name
    else:
        record["ply_file"] = attach(row.points, "ply")
        record["indices_file"] = attach(row.indices, "indices")
    record["files"] = 2
    if geometry := record["fit"]["plane"]:
        geometry["inlier_indices_file"] = attach(row.inliers, "plane")
    for marker in record["fit"]["circles"]:
        index = marker["circle_index"]
        marker["inlier_indices_file"] = attach(row.circle_inliers.get(index), "cir", index)
    return directory / plane_record_name(row.plane_id), record, copies, generated


def _fitted_region(row, record):
    """Keep the saved plane's original vertices and its own marker inliers."""
    if row.points is None or row.indices is None or row.inliers is None:
        raise ValueError(f"{row.old_record.name}: fit {row.old_fit_index} has no saved region to separate.")
    indices = np.load(row.indices, allow_pickle=False)
    plane_indices = np.load(row.inliers, allow_pickle=False)
    marker_indices = [np.load(path, allow_pickle=False) for path in row.circle_inliers.values()]
    wanted = np.unique(np.concatenate((plane_indices, *marker_indices)))
    fitted, local_rows = plane_region_rows(indices, np.isin(indices, wanted))
    if not len(plane_indices) or len(fitted) != len(wanted):
        raise ValueError(f"{row.old_record.name}: fit {row.old_fit_index} does not match the saved point numbers.")
    points = read_ply_xyz_rows(row.points, local_rows)
    geometry = record["fit"]["plane"]
    click = record.get("clicked")
    target = points.mean(axis=0) if click is None else np.asarray(click)
    nearest = points[np.argmin(np.linalg.norm(points - target, axis=1))]
    record.update(num_points=len(fitted), clicked=nearest.tolist(),
                  coarse_plane=[*geometry["normal"], geometry["d"]])
    return points, fitted


@dataclass(frozen=True)
class _ConvertedCircle:
    point: StickerPoint
    plane_id: int
    circle_index: int
    old_label: str
    new_label: str


def _converted_references(root, sources):
    names, ids, circles = {}, {}, []
    for scan, (directory, rows) in sources.items():
        for row in rows:
            names[scan, row.old_name, row.old_fit_index] = row.name
            ids[scan, row.old_group_id, row.old_fit_index] = row, directory / plane_record_name(row.plane_id)
            for marker in row.data["fit"]["circles"]:
                index = marker["circle_index"]
                point = StickerPoint(scan, marker_point(marker), circle_key(scan, row.old_group_id, index))
                circles.append(_ConvertedCircle(point, row.plane_id, index,
                                                f"{row.old_name}/cir{index}", f"{row.name}/cir{index}"))
    paths, unresolved = {}, []
    path = markers_path(root)
    if path.is_file():
        document = load_conversion_payload(path, MARKERS)
        document = migrate_markers_doc(document) or document
        unresolved = _move_marker_refs(document.get("observations", ()), sources, circles)
        paths[path] = MARKERS, document
    path = objects_path(root)
    if path.is_file():
        document = load_conversion_payload(path, OBJECTS)
        for face in stored_object_faces(document):
            for source in face_source_records(face):
                _move_source(source, ids, names)
        paths[path] = OBJECTS, document
    return paths, unresolved


def _move_marker_refs(observations, sources, circles):
    previous = [row for row in observations if row.get("class") == "sticker" and row.get("scan") in sources]
    points = [StickerPoint(row["scan"], row.get("xyz"),
                           circle_key(row["scan"], row.get("plane_id"), row.get("circle_index")))
              for row in previous]
    matches = correspond_stickers(points, [circle.point for circle in circles])
    for current, old in matches.previous_measurement_rows.items():
        circle, row = circles[current], previous[old]
        row.update(plane_id=circle.plane_id, circle_index=circle.circle_index)
        for field in ("source", "note"):
            label, separator, comment = str(row.get(field) or "").partition(";")
            if label == circle.old_label:
                row[field] = circle.new_label + separator + comment
    matched = set(matches.previous_measurement_rows.values())
    unresolved = []
    for index, row in enumerate(previous):
        if index not in matched:
            row.pop("plane_id", None)
            row.pop("circle_index", None)
            reason = ("several observations give the same point" if index in matches.ambiguous_previous
                      else "could not assign the marker by its centre")
            unresolved.append({"scan": row["scan"], "marker": row["marker"],
                               "source": row.get("source") or row.get("note") or row["marker"], "reason": reason})
    return unresolved


def unassigned_markers(root):
    """Read the conversion report's markers whose source could not be identified."""
    report = load_payload(Path(root) / MARK_CONVERSION_INDEX, MARK_PLANE_CONVERSION)
    return report.get("unassigned_markers", ())


def _move_source(source, ids, names):
    scan = source["scan"]
    if source.get("kind") == "mark" and "group_id" in source:
        key = scan, int(source.pop("group_id")), int(source.pop("plane_index", 0))
        if key not in ids:
            raise ValueError(f"{scan}: an object refers to a missing Mark fit ({key[1:]!r}).")
        row, new_record = ids[key]
        source.pop("group", None)
        source.update(plane_id=row.plane_id, plane=row.name)
        if source.get("fingerprint") and equivalent_group_version(row.old_record, source["fingerprint"]):
            source["fingerprint"] = file_digest(new_record)
    for reference in source.get("refs", ()):
        if "group" not in reference:
            continue
        name = str(reference.pop("group"))
        index = int(reference.pop("plane_index", 0))
        key = scan, name, index
        reference["plane"] = names.get(key, f"{name}/p{index}")


def _publish_conversion(root, sources, planes, mapping, archives, report):
    attachments = {destination: source for _, _, copies, _ in planes for destination, source in copies.items()}
    generated = {destination: operation for _, _, _, writes in planes for destination, operation in writes.items()}
    references = tuple(path for path in (markers_path(root), objects_path(root)) if path.is_file())
    backups = {root / _BACKUP / path.relative_to(root): path for path in references
               if not (root / _BACKUP / path.relative_to(root)).is_file()}
    mapping_path = root / MARK_CONVERSION_INDEX
    new_files = (*attachments, *generated, *(path for path, _, _, _ in planes), *backups)
    for path in new_files:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path.name} already exists. Conversion was not applied.")
    destinations = (*new_files, *references, mapping_path)
    with project_update(root, destinations, move_folders=archives):
        for destination, source in {**attachments, **backups}.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy_atomic(source, destination)
        for path, (write, value) in generated.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path, value)
        for path, record, _, _ in planes:
            path.parent.mkdir(parents=True, exist_ok=True)
            store_payload(path, MARK_PLANE, record, root=root)
        updated, unresolved = _converted_references(root, sources)
        for path, (kind, document) in updated.items():
            _publish_reference(root, path, kind, document)
        if objects_path(root) in updated:
            _check_catalogue_projection(root)
        earlier = [entry for entry in report.get("converted", ()) if entry["scan"] not in sources]
        unresolved[:0] = [entry for entry in report.get("unassigned_markers", ()) if entry["scan"] not in sources]
        store_payload(mapping_path, MARK_PLANE_CONVERSION,
                      {"converted": [*earlier, *mapping], "unassigned_markers": unresolved}, root=root)


def _publish_reference(root, path, kind, document):
    original, version = decode_conversion_record(kind, read_bytes(path), path)
    body = encode_payload(kind, document)
    validate_payload(path, kind, body)
    if version is None and original["body"] == body:
        return
    if kind is OBJECTS and any(entry["role"] == "operations" for entry in original["inputs"]):
        raise ValueError("The saved operation history refers to earlier Mark sources. The assignments were kept.")
    updated = {**original, "body": body}
    if version is None:
        write_json_atomic(path, updated, sync=True)
    else:
        publish_conversion(path, kind, updated, version, backup=root / _BACKUP / path.relative_to(root))
