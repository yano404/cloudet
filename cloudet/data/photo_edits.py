"""Validate edits to photogrammetry points and record changes to the saved observations."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cloudet.data.files import FileVersion, file_digest as digest_file
from cloudet.data.files import project_writer
from cloudet.data.records import edit_timestamp
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.formats import PHOTOGRAMMETRY, load_payload
from cloudet.data.photo_tables import nearby_photo_points, parse_photogrammetry_text, photo_point_from_cells, photo_use
from cloudet.data.photogrammetry import (
    PhotoPoint, PhotoSet, load_photogrammetry, photogrammetry_path, photogrammetry_payload,
    photogrammetry_update_paths, save_photogrammetry,
)

__all__ = ["COLUMNS", "PointCheck", "TableChangedMeanwhile", "apply_photo_rows", "validate_photo_rows", "photogrammetry_digest",
           "load_point_edits", "point_rows", "read_points_text", "save_imported_points", "save_point_table", "set_point_use"]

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
    p = photogrammetry_path(root)
    return digest_file(p) if p.is_file() else ""


def load_point_edits(root: str | Path) -> list:
    """The hand edits photogrammetry.json keeps (``edits``; none in a file the CLI wrote)."""
    p = photogrammetry_path(root)
    if not p.is_file():
        return []
    doc = load_payload(p, PHOTOGRAMMETRY)
    return list(doc.get("edits") or []) if isinstance(doc, dict) else []


def read_points_text(text: str, *, units: str = "mm") -> list[PhotoPoint]:
    """The points of a file as ``cloudet photogrammetry import`` reads it (ValueError: its format, or a name
    twice — the whole file is refused, as there)."""
    points = parse_photogrammetry_text(text, units=units)
    PhotoSet(points)  # a name twice: refused
    return points


def _text(v: float) -> str:
    return repr(float(v))


def _sigmas(p: PhotoPoint) -> list[str]:
    if p.covariance is not None:
        return [f"{math.sqrt(v):g}" for v in np.diag(np.asarray(p.covariance, float))]
    if p.sigma_mm is not None:
        return [f"{p.sigma_mm:g}"] * 3
    return ["", "", ""]


def point_rows(points: PhotoSet | None, *, source: str = "photogrammetry.json") -> list[dict]:
    """The points as the table's text rows (each with its point, kept when the row is not changed)."""
    out = []
    for p in points.points if points is not None else ():
        sx, sy, sz = _sigmas(p)
        out.append({"name": p.name, "x": _text(p.xyz[0]), "y": _text(p.xyz[1]), "z": _text(p.xyz[2]),
                    "sx": sx, "sy": sy, "sz": sz, "use": "true" if p.use else "false", "note": p.note,
                    "source": source, "point": p})
    return out


def _unchanged(edited_row: dict) -> PhotoPoint | None:
    """The row's point when the row still reads as it did (then kept as it is)."""
    original_point = edited_row.get("point")
    if original_point is None:
        return None
    sx, sy, sz = _sigmas(original_point)
    same = (edited_row.get("name", "").strip() == original_point.name
            and [edited_row.get(k, "").strip() for k in ("sx", "sy", "sz")] == [sx, sy, sz]
            and edited_row.get("note", "") == original_point.note
            and photo_use(edited_row.get("use", "")) == original_point.use)
    if not same:
        return None
    try:
        xyz = [float(edited_row[k]) for k in ("x", "y", "z")]
    except (KeyError, ValueError):
        return None
    return original_point if xyz == list(original_point.xyz) else None


def validate_photo_rows(rows: list[dict], *, default_sigma_mm: float | None = None,
               file_sigma_mm: float | None = None) -> tuple[list[PhotoPoint | None], list[PointCheck]]:
    """Each row's point (None for a row with an error) and every row's checks: no name, a name twice, a value that
    is not a number, σ for some axes only or not > 0 (errors); two names for one point (notices); no σ: the file's or the setting's default (said, not a notice)."""
    out: list[PhotoPoint | None] = []
    checks: list[PointCheck] = []
    seen: dict[str, int] = {}
    for i, row in enumerate(rows):
        try:
            point = _unchanged(row)
            if point is None:
                previous = row.get("point")
                axes = [row.get(key, "").strip() for key in ("sx", "sy", "sz")]
                covariance = previous.covariance if previous is not None and axes == _sigmas(previous) else None
                point = photo_point_from_cells(row, editing=True, retained_covariance=covariance)
        except ValueError as e:
            checks.append(PointCheck(i, "error", str(e)))
            out.append(None)
            continue
        if point.name in seen:
            checks.append(PointCheck(i, "error", f"{point.name}: the name is in row {seen[point.name] + 1} too"))
            out.append(None)
            continue
        seen[point.name] = i
        out.append(point)
        if point.sigma_mm is None and point.covariance is None:
            default_sigma, where = (file_sigma_mm, "file") if file_sigma_mm is not None else (default_sigma_mm, "setting")
            checks.append(PointCheck(i, "info",
                                     f"σ: default {default_sigma:g} mm ({where})"
                                     if default_sigma is not None else "σ: no default"))
    good = [p for p in out if p is not None]
    for pair in nearby_photo_points(good):
        checks.append(PointCheck(seen[pair.first], "notice", pair.proximity_warning()))
    return out, sorted(checks, key=lambda c: (c.row, c.level != "error"))


def _json(p: PhotoPoint | None) -> dict | None:
    if p is None:
        return None
    d = {"xyz": list(p.xyz), "use": p.use}
    if p.sigma_mm is not None:
        d["sigma_mm"] = p.sigma_mm
    if p.covariance is not None:
        d["covariance"] = [list(row) for row in p.covariance]
    if p.note:
        d["note"] = p.note
    return d


def apply_photo_rows(base: PhotoSet | None, rows: list[dict], points: list[PhotoPoint | None], *,
               at: str | None = None, why: str = "typed") -> tuple[PhotoSet, list[dict]]:
    """The points the checked rows make (:func:`validate_photo_rows`; ValueError when a row has an error), in the rows'
    order, the file's default σ kept; and the edits: each point added, changed or removed (when, the value
    before, ``why``: typed / pasted / read from a file)."""
    if any(p is None for p in points):
        raise ValueError("rows with an error cannot be saved: fix them first")
    at = at or edit_timestamp()
    old = {p.name: p for p in (base.points if base is not None else ())}
    new = {p.name: p for p in points}
    edits = []
    for name in old.keys() - new.keys():
        edits.append({"at": at, "op": "remove point", "target": name, "before": _json(old[name]), "after": None})
    for p in points:
        b = old.get(p.name)
        if b is not None and b == p:
            continue
        edits.append({"at": at, "op": "set point", "target": p.name, "before": _json(b), "after": _json(p),
                      "why": why})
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
        recorded = load_point_edits(root) + list(edits)
        previous = load_photogrammetry(root)
        if not edits and previous == points:
            return photogrammetry_path(root)
        action = record_operation(EDIT_PHOTOGRAMMETRY, targets=tuple(f"photo:{edit['target']}" for edit in edits),
                                  values={"changes": edits, "order": [point.name for point in points.points],
                                          "sigma_mm": points.sigma_mm, "previous_order": _saved_point_order(previous)})
        with publish_project_actions(root, (action,), photogrammetry_update_paths(root)) as provenance:
            return save_photogrammetry(root, points, edits=recorded, inputs=(provenance,))


def _saved_point_order(points):
    return None if points is None else [point.name for point in points.points]


def set_point_use(root, values, *, expected_version=None, expected_points=None):
    """Save point inclusion and return the selected records before and after the edit."""
    path = photogrammetry_path(root)
    with project_writer(root):
        if not path.is_file() or (expected_version is not None and FileVersion.from_stat(path.stat()) != expected_version):
            raise TableChangedMeanwhile("The photogrammetry points changed. Select the points again.")
        base = load_photogrammetry(root)
        previous = {point.name: point for point in base.points if point.name in values}
        if previous.keys() != values.keys():
            raise TableChangedMeanwhile("A selected photogrammetry point was removed.")
        if expected_points is not None and previous != expected_points:
            raise TableChangedMeanwhile("The selected points changed after this edit.")
        updated = {name: replace(point, use=values[name]) for name, point in previous.items()}
        if updated != previous:
            points = [updated.get(point.name, point) for point in base.points]
            changed, edits = apply_photo_rows(base, [], points, why="set use by hand")
            save_photogrammetry(root, changed, edits=load_point_edits(root) + edits)
        return previous, updated
