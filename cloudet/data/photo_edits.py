"""Validate edits to photogrammetry points and record changes to the saved observations."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cloudet.data.files import file_digest_if_present, project_writer
from cloudet.data.records import edit_timestamp
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.photo_tables import nearby_photo_points, parse_photogrammetry_text, photo_point_from_cells, photo_use
from cloudet.data.photogrammetry import (
    PhotoPoint, PhotoSet, load_photogrammetry, photogrammetry_from_payload, photogrammetry_path, photogrammetry_payload,
    photogrammetry_update_paths, photogrammetry_values_version, read_photogrammetry_document, save_photogrammetry,
)

__all__ = ["COLUMNS", "PointCheck", "TableChangedMeanwhile", "apply_photo_rows", "validate_photo_rows", "photogrammetry_digest",
           "load_point_edits", "point_rows", "read_points_text", "save_imported_points", "save_point_table"]

COLUMNS = ("name", "x", "y", "z", "sx", "sy", "sz", "use", "note")
IMPORT_PHOTOGRAMMETRY = "register.photo.import"
EDIT_PHOTOGRAMMETRY = "register.photo.edit"


@dataclass(frozen=True)
class PointCheck:
    row: int  # the row's index in the table
    level: str  # "error" (not saved until fixed) | "notice" | "info" (said, not counted)
    text: str


class TableChangedMeanwhile(ValueError):
    """photogrammetry.json is not the file the table was read from."""


def photogrammetry_digest(root: str | Path) -> str:
    """The SHA-256 of photogrammetry.json as it is now ("" without one)."""
    return file_digest_if_present(photogrammetry_path(root)) or ""


def load_point_edits(root: str | Path) -> list:
    """The hand edits photogrammetry.json keeps (``edits``; none in a file the CLI wrote)."""
    path = photogrammetry_path(root)
    if not path.is_file():
        return []
    return _point_edits(read_photogrammetry_document(path))


def _point_edits(document):
    return list(document.get("edits") or [])


def read_points_text(text: str, *, units: str = "mm") -> list[PhotoPoint]:
    """The points of a file as ``cloudet photogrammetry import`` reads it (ValueError: its format, or a name
    twice — the whole file is refused, as there)."""
    points = parse_photogrammetry_text(text, units=units)
    PhotoSet(points)  # a name twice: refused
    return points


def _coordinate_text(value: float) -> str:
    return repr(float(value))


def _sigma_cells(point: PhotoPoint) -> list[str]:
    if point.covariance is not None:
        return [f"{math.sqrt(variance):g}" for variance in np.diag(np.asarray(point.covariance, float))]
    if point.sigma_mm is not None:
        return [f"{point.sigma_mm:g}"] * 3
    return ["", "", ""]


def point_rows(points: PhotoSet | None, *, source: str = "photogrammetry.json") -> list[dict]:
    """The points as the table's text rows (each with its point, kept when the row is not changed)."""
    rows = []
    for point in points.points if points is not None else ():
        sigma_x, sigma_y, sigma_z = _sigma_cells(point)
        rows.append({"name": point.name, "x": _coordinate_text(point.xyz[0]),
                     "y": _coordinate_text(point.xyz[1]), "z": _coordinate_text(point.xyz[2]),
                     "sx": sigma_x, "sy": sigma_y, "sz": sigma_z,
                     "use": "true" if point.use else "false", "note": point.note, "source": source, "point": point})
    return rows


def _unchanged_photo_point(edited_row: dict) -> PhotoPoint | None:
    """The row's point when the row still reads as it did (then kept as it is)."""
    original_point = edited_row.get("point")
    if original_point is None:
        return None
    original_sigmas = _sigma_cells(original_point)
    same = (edited_row.get("name", "").strip() == original_point.name
            and [edited_row.get(key, "").strip() for key in ("sx", "sy", "sz")] == original_sigmas
            and edited_row.get("note", "") == original_point.note
            and photo_use(edited_row.get("use", "")) == original_point.use)
    if not same:
        return None
    try:
        xyz = [float(edited_row[key]) for key in ("x", "y", "z")]
    except (KeyError, ValueError):
        return None
    return original_point if xyz == list(original_point.xyz) else None


def validate_photo_rows(rows: list[dict], *, default_sigma_mm: float | None = None,
                        file_sigma_mm: float | None = None) -> tuple[list[PhotoPoint | None], list[PointCheck]]:
    """Read each point and report invalid rows, nearby points and defaults used."""
    points: list[PhotoPoint | None] = []
    checks: list[PointCheck] = []
    row_by_name: dict[str, int] = {}
    for row_index, row in enumerate(rows):
        try:
            point = _unchanged_photo_point(row)
            if point is None:
                previous = row.get("point")
                sigma_cells = [row.get(key, "").strip() for key in ("sx", "sy", "sz")]
                covariance = previous.covariance if previous is not None and sigma_cells == _sigma_cells(previous) else None
                point = photo_point_from_cells(row, editing=True, retained_covariance=covariance)
        except ValueError as error:
            checks.append(PointCheck(row_index, "error", str(error)))
            points.append(None)
            continue
        if point.name in row_by_name:
            checks.append(PointCheck(row_index, "error", f"{point.name}: the name is in row {row_by_name[point.name] + 1} too"))
            points.append(None)
            continue
        row_by_name[point.name] = row_index
        points.append(point)
        if point.sigma_mm is None and point.covariance is None:
            default_sigma, source = (file_sigma_mm, "file") if file_sigma_mm is not None else (default_sigma_mm, "setting")
            checks.append(PointCheck(row_index, "info",
                                     f"σ: default {default_sigma:g} mm ({source})"
                                     if default_sigma is not None else "σ: no default"))
    for pair in nearby_photo_points([point for point in points if point is not None]):
        checks.append(PointCheck(row_by_name[pair.first], "notice", pair.proximity_warning()))
    return points, sorted(checks, key=lambda check: (check.row, check.level != "error"))


def _point_edit_values(point: PhotoPoint | None) -> dict | None:
    if point is None:
        return None
    values = {"xyz": list(point.xyz), "use": point.use}
    if point.sigma_mm is not None:
        values["sigma_mm"] = point.sigma_mm
    if point.covariance is not None:
        values["covariance"] = [list(row) for row in point.covariance]
    if point.note:
        values["note"] = point.note
    return values


def apply_photo_rows(base: PhotoSet | None, rows: list[dict], points: list[PhotoPoint | None], *,
               at: str | None = None, why: str = "typed") -> tuple[PhotoSet, list[dict]]:
    """The points the checked rows make (:func:`validate_photo_rows`; ValueError when a row has an error), in the rows'
    order, the file's default σ kept; and the edits: each point added, changed or removed (when, the value
    before, ``why``: typed / pasted / read from a file)."""
    if any(point is None for point in points):
        raise ValueError("rows with an error cannot be saved: fix them first")
    at = at or edit_timestamp()
    previous = {point.name: point for point in (base.points if base is not None else ())}
    current = {point.name: point for point in points}
    edits = []
    for name in previous.keys() - current.keys():
        edits.append({"at": at, "op": "remove point", "target": name,
                      "before": _point_edit_values(previous[name]), "after": None})
    for point in points:
        before = previous.get(point.name)
        if before is not None and before == point:
            continue
        edits.append({"at": at, "op": "set point", "target": point.name, "before": _point_edit_values(before),
                      "after": _point_edit_values(point), "why": why})
    return PhotoSet(list(points), sigma_mm=None if base is None else base.sigma_mm), edits


def save_imported_points(root, points, source, *, inputs=(), based_on=None):
    """Replace the photo points with a confirmed import and record its source."""
    with project_writer(root):
        if based_on is not None and photogrammetry_digest(root) != based_on:
            raise TableChangedMeanwhile("registration/photogrammetry.json changed during confirmation. Read file… again.")
        previous = load_photogrammetry(root)
        action = record_operation(IMPORT_PHOTOGRAMMETRY, values={
            "file": Path(source).name, "inputs": inputs, "points": photogrammetry_payload(points),
            "previous_order": _saved_point_order(previous),
            "previous_photo_version": photogrammetry_values_version(previous),
        })
        with publish_project_actions(root, (action,), photogrammetry_update_paths(root)) as provenance:
            path = save_photogrammetry(root, points, inputs=(*inputs, provenance))
        return path, previous


def save_point_table(root: str | Path, points: PhotoSet, edits: list[dict], *, based_on: str) -> Path:
    """Write photogrammetry.json with the edits added to those it keeps, only over the file the table was read
    from (``based_on``: :func:`photogrammetry_digest` then): another writer's file is not overwritten
    (:class:`TableChangedMeanwhile`, nothing written)."""
    with project_writer(root):
        if photogrammetry_digest(root) != based_on:
            raise TableChangedMeanwhile("registration/photogrammetry.json changed since the table was read (saved from "
                                        "another window or the CLI?): nothing was written; read it again")
        path = photogrammetry_path(root)
        try:
            document = read_photogrammetry_document(path)
        except FileNotFoundError:
            previous, recorded = None, list(edits)
        else:
            recorded = _point_edits(document) + list(edits)
            previous = photogrammetry_from_payload(path, document)
        if not edits and previous == points:
            return path
        action = record_operation(EDIT_PHOTOGRAMMETRY, targets=tuple(f"photo:{edit['target']}" for edit in edits),
                                  values={"changes": edits, "order": [point.name for point in points.points],
                                          "sigma_mm": points.sigma_mm, "previous_order": _saved_point_order(previous),
                                          "previous_photo_version": photogrammetry_values_version(previous)})
        with publish_project_actions(root, (action,), photogrammetry_update_paths(root)) as provenance:
            return save_photogrammetry(root, points, edits=recorded, inputs=(provenance,))


def _saved_point_order(points):
    return None if points is None else [point.name for point in points.points]
