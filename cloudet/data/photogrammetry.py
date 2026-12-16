"""Photogrammetry point and match files, and their domain values."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.data.files import json_digest
from cloudet.data.records import previous_record_path
from cloudet.data.formats import PHOTOGRAMMETRY, load_payload, store_payload
from cloudet.data.record_validation import require_observation_sigma, require_photo_point_types



PHOTOGRAMMETRY_VERSION = 1


PHOTOGRAMMETRY_FILE = "photogrammetry.json"


UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 1e-3, "µm": 1e-3, "in": 25.4}


def photogrammetry_unit_mm(units: str) -> float:
    """Return the millimetres per unit of a photo coordinate."""
    if units not in UNITS:
        raise ValueError(f"unsupported units {units!r} (use one of {', '.join(UNITS)})")
    return UNITS[units]


@dataclass(frozen=True)
class PhotoPoint:
    """One photogrammetry point (mm, the photogrammetry frame).

    ``sigma_mm``: noise per coordinate; ``covariance``: its 3×3 covariance
    (mm²) when given instead. Neither: the file's ``sigma_mm``.
    """

    name: str
    xyz: tuple[float, float, float]
    use: bool = True
    sigma_mm: float | None = None
    covariance: tuple | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a photogrammetry point needs a name")
        require_photo_point_types(vars(self), self.name)
        if len(self.xyz) != 3:
            raise ValueError(f"{self.name}: xyz must have 3 values")
        xyz = tuple(float(coordinate) for coordinate in self.xyz)
        if not all(math.isfinite(coordinate) for coordinate in xyz):
            raise ValueError(f"{self.name}: non-finite coordinate {xyz}")
        object.__setattr__(self, "xyz", xyz)
        if self.sigma_mm is not None and not (math.isfinite(self.sigma_mm) and self.sigma_mm > 0):
            raise ValueError(f"{self.name}: sigma_mm must be a positive number")
        if self.covariance is not None:
            covariance = np.asarray(self.covariance, dtype=np.float64)
            if covariance.shape != (3, 3) or not np.all(np.isfinite(covariance)):
                raise ValueError(f"{self.name}: covariance must be a finite 3×3 matrix")
            covariance = 0.5 * (covariance + covariance.T)
            if np.linalg.eigvalsh(covariance)[0] <= 0:
                raise ValueError(f"{self.name}: covariance must be positive definite")
            object.__setattr__(self, "covariance", tuple(tuple(float(value) for value in row) for row in covariance))


@dataclass
class PhotoSet:
    """The photogrammetry points and the default noise per coordinate (mm)."""

    points: list[PhotoPoint] = field(default_factory=list)
    sigma_mm: float | None = None

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for point in self.points:
            if point.name in seen:
                raise ValueError(f"point {point.name!r} is listed twice")
            seen.add(point.name)
        require_observation_sigma(self.sigma_mm, "photogrammetry.sigma_mm")
        if self.sigma_mm is not None and not (math.isfinite(self.sigma_mm) and self.sigma_mm > 0):
            raise ValueError("sigma_mm must be a positive number")

    def used(self) -> list[PhotoPoint]:
        """Return the points currently in use in their recorded order."""
        return [point for point in self.points if point.use]

    def get(self, name: str) -> PhotoPoint | None:
        """Look up one measured point by name."""
        return next((point for point in self.points if point.name == name), None)

    def covariance_of(self, p: PhotoPoint, default_sigma_mm: float | None = None) -> np.ndarray:
        """3×3 covariance (mm²) of ``p``: its own, its sigma, the file's, or ``default_sigma_mm``."""
        if p.covariance is not None:
            return np.asarray(p.covariance, dtype=np.float64)
        sigma = p.sigma_mm if p.sigma_mm is not None else self.sigma_mm
        if sigma is None:
            sigma = default_sigma_mm
        if sigma is None:
            raise ValueError(f"{p.name}: no sigma_mm (set it in photogrammetry.json or in the settings)")
        return float(sigma) ** 2 * np.eye(3)


def photogrammetry_path(root: str | Path) -> Path:
    """``<root>/registration/photogrammetry.json``."""
    return Path(root) / "registration" / PHOTOGRAMMETRY_FILE


def _point_to_json(point: PhotoPoint, where: str) -> dict:
    require_photo_point_types(vars(point), where)
    document: dict = {"name": point.name, "xyz": [float(coordinate) for coordinate in point.xyz]}
    if not point.use:
        document["use"] = False
    if point.sigma_mm is not None:
        document["sigma_mm"] = float(point.sigma_mm)
    if point.covariance is not None:
        document["covariance"] = [list(row) for row in point.covariance]
    if point.note:
        document["note"] = point.note
    return document


def _point_from_json(payload: dict, index: int, unit_mm: float) -> PhotoPoint:
    if not isinstance(payload, dict):
        raise ValueError(f"points[{index}] must be an object")
    for key in ("name", "xyz"):
        if key not in payload:
            raise ValueError(f"points[{index}] is missing '{key}'")
    try:
        xyz = [float(coordinate) * unit_mm for coordinate in payload["xyz"]]
        sigma = payload.get("sigma_mm")
        return PhotoPoint(
            name=str(payload["name"]),
            xyz=tuple(xyz),
            use=bool(payload.get("use", True)),
            sigma_mm=None if sigma is None else float(sigma),
            covariance=None if payload.get("covariance") is None else tuple(tuple(map(float, row))
                                                                           for row in payload["covariance"]),
            note=str(payload.get("note", "")),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"points[{index}]: {error}") from error


def photogrammetry_update_paths(root: str | Path) -> tuple[Path, Path]:
    """Include the earlier copy replaced when saving the photo points."""
    path = photogrammetry_path(root)
    return path, previous_record_path(path)


def photogrammetry_values_version(points: PhotoSet | None) -> str | None:
    """Identify the measured values and row order before a table edit."""
    return None if points is None else json_digest(photogrammetry_payload(points))


def photogrammetry_payload(points: PhotoSet, *, edits: list | None = None) -> dict:
    """Encode the photo points and their optional edit records in millimetres."""
    doc = {"version": PHOTOGRAMMETRY_VERSION, "units": "mm"}
    require_observation_sigma(points.sigma_mm, "photogrammetry.sigma_mm")
    if points.sigma_mm is not None:
        doc["sigma_mm"] = float(points.sigma_mm)
    doc["points"] = [_point_to_json(point, f"points[{index}]") for index, point in enumerate(points.points)]
    if edits:
        doc["edits"] = list(edits)
    return doc


def save_photogrammetry(root: str | Path, points: PhotoSet, *, edits: list | None = None, inputs=()) -> Path:
    """Save the photo points, keeping their prior file and optional edit records."""
    return store_payload(photogrammetry_path(root), PHOTOGRAMMETRY, photogrammetry_payload(points, edits=edits),
                         root=root, inputs=inputs, backup_previous=True)


def load_photogrammetry(root: str | Path, *, contents=None) -> PhotoSet | None:
    """Read ``registration/photogrammetry.json`` (coordinates in mm); ``None`` if absent."""
    path = photogrammetry_path(root)
    try:
        document = read_photogrammetry_document(path, contents=contents)
    except FileNotFoundError:
        return None
    return photogrammetry_from_payload(path, document)


def read_photogrammetry_document(path: Path, *, contents: bytes | None = None) -> dict:
    """Read the current photo table, including the recorded edits."""
    return load_payload(path, PHOTOGRAMMETRY, contents=contents)


def photogrammetry_from_payload(path, doc):
    """Read validated photogrammetry values in millimetres."""
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: top level must be an object")
    version = int(doc.get("version", 1))
    if version > PHOTOGRAMMETRY_VERSION:
        raise ValueError(f"{path}: unsupported photogrammetry version {version}")
    try:
        unit_mm = photogrammetry_unit_mm(str(doc.get("units", "mm")))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    point_records = doc.get("points")
    if not isinstance(point_records, list):
        raise ValueError(f"{path}: 'points' must be a list")
    sigma = doc.get("sigma_mm")
    try:
        return PhotoSet([_point_from_json(record, index, unit_mm) for index, record in enumerate(point_records)],
                        sigma_mm=None if sigma is None else float(sigma))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
