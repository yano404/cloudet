"""Resolve earlier named positions into stable catalogue links."""

from dataclasses import replace
from pathlib import Path

from cloudet.data.device_positions import position_record_paths
from cloudet.data.files import copy_atomic, json_file_bytes, read_bytes
from cloudet.data.formats import MARKERS, REFERENCES, SCANS, encode_payload, store_payload
from cloudet.data.markers import markers_doc
from cloudet.data.project_updates import project_update
from cloudet.data.record_backups import converted_backup_path, position_backup_path
from cloudet.data.records import previous_record_path, record_document
from cloudet.data.references import reference_points_payload
from cloudet.data.scans import DevicePosition, legacy_position_id, scans_payload
from cloudet.migrate.position_input_archives import archive_position_input, preview_position_archive
from cloudet.migrate.record_conversion import ConversionPreview


def migrate_position_links(root: Path, scans, markers, references, *, dry_run: bool, preview=None) -> tuple[Path, ...]:
    """Plan or save the catalogue and its observation links as one update."""
    observations = list(markers or ())
    points = references.points if references else []
    rows = [*observations, *(row for point in points for row in point.observations)]
    if scans is None:
        if any(row.position or row.position_id for row in rows):
            raise ValueError("The observations refer to device positions, but scans.json is missing.")
        return ()
    catalogue = _build_position_catalogue(scans, rows, references)
    if catalogue == scans.positions and not any(row.position for row in (*scans, *rows)):
        _check_catalogue_links(rows, catalogue)
        return ()

    aliases = {position.legacy_name: position.id for position in catalogue if position.legacy_name}
    converted_scans = replace(scans, positions=catalogue, scans=[_resolve_position_link(row, aliases) for row in scans])
    converted_markers = [_resolve_position_link(row, aliases) for row in observations]
    converted_points = [replace(point, observations=[_resolve_position_link(row, aliases) for row in point.observations])
                        for point in points]
    _check_catalogue_links([*converted_scans, *converted_markers,
                  *(row for point in converted_points for row in point.observations)], catalogue)
    scans_path, marker_path, refs_path = position_record_paths(root)
    changes = {}
    if converted_scans != scans:
        changes[scans_path] = (SCANS, scans_payload(converted_scans))
    if any(before is not after for before, after in zip(observations, converted_markers)):
        marker_values = markers_doc(replace(markers, observations=converted_markers))
        changes[marker_path] = (MARKERS, marker_values)
    if any(before is not after for point, converted in zip(points, converted_points)
           for before, after in zip(point.observations, converted.observations)):
        refs_values = reference_points_payload(replace(references, points=converted_points))
        changes[refs_path] = (REFERENCES, refs_values)
    archives = tuple(converted_backup_path(position_backup_path(path)) for path in changes)
    if dry_run and preview is not None:
        _preview_position_records(root, changes, preview)
    elif changes and not dry_run:
        writer_targets = (*changes, *archives)
        if marker_path in changes:
            writer_targets = (*writer_targets, previous_record_path(marker_path))
        _publish_position_records(root, changes, writer_targets)
    return (*changes, *archives)


def _build_position_catalogue(scans, observations, references):
    names = dict.fromkeys(row.position for row in (*scans, *observations) if row.position)
    requested = {row.position_id for row in observations if row.position_id}
    for edit in references.edits if references is not None else ():
        for field in ("before", "after"):
            row = edit.get(field)
            name = row.get("position") if isinstance(row, dict) else None
            if isinstance(name, str) and name and legacy_position_id(name) in requested:
                names.setdefault(name)
    stored = {position.legacy_name for position in scans.positions}
    added = (DevicePosition.create(name, "migrated named position", actor="migration", legacy=True)
             for name in names if name not in stored)
    return (*scans.positions, *added)


def _resolve_position_link(row, aliases):
    if not row.position:
        return row
    return replace(row, position_id=row.position_id or aliases[row.position], position="")


def _check_catalogue_links(rows, catalogue):
    positions = {position.id for position in catalogue}
    if missing := {row.position_id for row in rows if row.position_id} - positions:
        raise ValueError(f"Observations name unknown positions: {', '.join(sorted(missing))}.")


def _publish_position_records(root, changes, targets):
    with project_update(root, targets):
        for original in changes:
            backup = position_backup_path(original)
            if backup.exists() and read_bytes(backup) != read_bytes(original):
                raise ValueError(f"{original.name}: the position backup already holds a different record")
            if not backup.exists():
                copy_atomic(original, backup)
        for path, (kind, values) in changes.items():
            store_payload(path, kind, values, root=root, backup_previous=kind is MARKERS)
            archive_position_input(root, path)


def _preview_position_records(root, changes, preview):
    for path, (kind, values) in changes.items():
        planned = preview.get(path)
        original = read_bytes(path) if planned is None else planned.converted
        document = record_document(kind, encode_payload(kind, values))
        preview_position_archive(root, path, document, original, preview)
        preview[path] = ConversionPreview(original, json_file_bytes(document))
