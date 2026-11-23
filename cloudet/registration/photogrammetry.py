"""Photogrammetry points: the file, matching them to the LLP stickers, and the
observations they give the joint adjustment.

Photogrammetry measures the centre of each sticker's silver dot (no target
thickness correction), the same point as a sticker's ``xyz`` in
``markers.json`` version 3. Its frame has nothing to do with the scans'
(origin, axes and even scale differ), and its point names are its own, so
the stickers are matched by the layout of the points alone (see
:func:`match_auto`).

Files::

    <root>/registration/
      photogrammetry.json          the points (mm, the photogrammetry frame)
      photogrammetry_matches.json  which point is which sticker, and the similarity

``photogrammetry.json``::

    {"version": 1, "units": "mm", "sigma_mm": 0.2,
     "points": [{"name": "P7", "xyz": [..], "sigma_mm": 0.15},
                {"name": "P8", "xyz": [..], "covariance": [[..], [..], [..]], "use": false, "note": ".."}]}

``units`` may be ``mm`` (written), ``cm``, ``m``, ``um`` or ``in``: coordinates
are read in mm. Sigmas and covariances are always mm / mm².
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.registration._jsonio import read_json, write_json_atomic

__all__ = [
    "PHOTOGRAMMETRY_VERSION",
    "UNITS",
    "PhotoPoint",
    "PhotoSet",
    "load_photogrammetry",
    "parse_photogrammetry_text",
    "photogrammetry_path",
    "read_photogrammetry_csv",
    "save_photogrammetry",
]

PHOTOGRAMMETRY_VERSION = 1
PHOTOGRAMMETRY_FILE = "photogrammetry.json"

# Length of one unit in mm.
UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 1e-3, "µm": 1e-3, "in": 25.4}


def _unit_mm(units: str) -> float:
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
        if len(self.xyz) != 3:
            raise ValueError(f"{self.name}: xyz must have 3 values")
        xyz = tuple(float(v) for v in self.xyz)
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"{self.name}: non-finite coordinate {xyz}")
        object.__setattr__(self, "xyz", xyz)
        if self.sigma_mm is not None and not (math.isfinite(self.sigma_mm) and self.sigma_mm > 0):
            raise ValueError(f"{self.name}: sigma_mm must be a positive number")
        if self.covariance is not None:
            C = np.asarray(self.covariance, dtype=np.float64)
            if C.shape != (3, 3) or not np.all(np.isfinite(C)):
                raise ValueError(f"{self.name}: covariance must be a finite 3×3 matrix")
            C = 0.5 * (C + C.T)
            if np.linalg.eigvalsh(C)[0] <= 0:
                raise ValueError(f"{self.name}: covariance must be positive definite")
            object.__setattr__(self, "covariance", tuple(tuple(float(v) for v in row) for row in C))


@dataclass
class PhotoSet:
    """The photogrammetry points and the default noise per coordinate (mm)."""

    points: list[PhotoPoint] = field(default_factory=list)
    sigma_mm: float | None = None

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for p in self.points:
            if p.name in seen:
                raise ValueError(f"point {p.name!r} is listed twice")
            seen.add(p.name)
        if self.sigma_mm is not None and not (math.isfinite(self.sigma_mm) and self.sigma_mm > 0):
            raise ValueError("sigma_mm must be a positive number")

    def used(self) -> list[PhotoPoint]:
        return [p for p in self.points if p.use]

    def get(self, name: str) -> PhotoPoint | None:
        return next((p for p in self.points if p.name == name), None)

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


def _point_to_json(p: PhotoPoint) -> dict:
    d: dict = {"name": p.name, "xyz": [float(v) for v in p.xyz]}
    if not p.use:
        d["use"] = False
    if p.sigma_mm is not None:
        d["sigma_mm"] = float(p.sigma_mm)
    if p.covariance is not None:
        d["covariance"] = [list(row) for row in p.covariance]
    if p.note:
        d["note"] = p.note
    return d


def _point_from_json(d: dict, index: int, unit: float) -> PhotoPoint:
    if not isinstance(d, dict):
        raise ValueError(f"points[{index}] must be an object")
    for key in ("name", "xyz"):
        if key not in d:
            raise ValueError(f"points[{index}] is missing '{key}'")
    try:
        xyz = [float(v) * unit for v in d["xyz"]]
        sigma = d.get("sigma_mm")
        return PhotoPoint(
            name=str(d["name"]),
            xyz=tuple(xyz),
            use=bool(d.get("use", True)),
            sigma_mm=None if sigma is None else float(sigma),
            covariance=None if d.get("covariance") is None else tuple(tuple(r) for r in d["covariance"]),
            note=str(d.get("note", "")),
        )
    except (TypeError, ValueError) as e:
        raise ValueError(f"points[{index}]: {e}") from e


def save_photogrammetry(root: str | Path, points: PhotoSet) -> Path:
    """Write ``registration/photogrammetry.json`` (mm, atomic); return its path."""
    doc: dict = {"version": PHOTOGRAMMETRY_VERSION, "units": "mm"}
    if points.sigma_mm is not None:
        doc["sigma_mm"] = float(points.sigma_mm)
    doc["points"] = [_point_to_json(p) for p in points.points]
    return write_json_atomic(photogrammetry_path(root), doc)


def load_photogrammetry(root: str | Path) -> PhotoSet | None:
    """Read ``registration/photogrammetry.json`` (coordinates in mm); ``None`` if absent."""
    path = photogrammetry_path(root)
    if not path.is_file():
        return None
    doc = read_json(path)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: top level must be an object")
    version = int(doc.get("version", 1))
    if version > PHOTOGRAMMETRY_VERSION:
        raise ValueError(f"{path}: unsupported photogrammetry version {version}")
    try:
        unit = _unit_mm(str(doc.get("units", "mm")))
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    raw = doc.get("points")
    if not isinstance(raw, list):
        raise ValueError(f"{path}: 'points' must be a list")
    sigma = doc.get("sigma_mm")
    try:
        return PhotoSet([_point_from_json(d, i, unit) for i, d in enumerate(raw)],
                        sigma_mm=None if sigma is None else float(sigma))
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


# --- CSV / pasted text -------------------------------------------------------

_COLUMNS = {
    "name": ("name", "point", "id", "target", "label"),
    "x": ("x", "x_mm"),
    "y": ("y", "y_mm"),
    "z": ("z", "z_mm"),
    "sigma_mm": ("sigma_mm", "sigma", "s"),
    "sx": ("sx", "sigma_x"),
    "sy": ("sy", "sigma_y"),
    "sz": ("sz", "sigma_z"),
    "use": ("use", "enabled"),
    "note": ("note", "comment"),
}
_NO = {"0", "no", "n", "false", "f", "off"}


def _is_number(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def parse_photogrammetry_text(text: str, *, units: str = "mm") -> list[PhotoPoint]:
    """Points from CSV / TSV / pasted text: ``name, x, y, z`` and optionally
    ``sigma_mm`` (or ``sx, sy, sz``), ``use``, ``note``, by header. Without a
    header the columns are ``name, x, y, z``. Coordinates are in ``units``
    (read in mm); sigmas in mm."""
    unit = _unit_mm(units)
    sample = text.strip()
    if not sample:
        return []
    delim = "\t" if "\t" in sample.splitlines()[0] else ","
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(sample), delimiter=delim) if any(c.strip() for c in r)]
    head = [c.lower() for c in rows[0]]
    if len(head) >= 4 and _is_number(head[1]):
        cols = {"name": 0, "x": 1, "y": 2, "z": 3}
        body = rows
    else:
        cols = {}
        for key, names in _COLUMNS.items():
            for i, h in enumerate(head):
                if h in names:
                    cols[key] = i
                    break
        missing = [k for k in ("name", "x", "y", "z") if k not in cols]
        if missing:
            raise ValueError(f"missing column(s): {', '.join(missing)}")
        body = rows[1:]

    def cell(row, key):
        i = cols.get(key)
        return row[i] if i is not None and i < len(row) else ""

    out = []
    for k, row in enumerate(body, start=1):
        try:
            sx, sy, sz = (cell(row, c) for c in ("sx", "sy", "sz"))
            cov = None
            if sx and sy and sz:
                cov = tuple(tuple(float(v) ** 2 if i == j else 0.0 for j, v in enumerate((sx, sy, sz)))
                            for i in range(3))
            sigma = cell(row, "sigma_mm")
            out.append(PhotoPoint(
                name=cell(row, "name"),
                xyz=tuple(float(cell(row, c)) * unit for c in ("x", "y", "z")),
                use=cell(row, "use").lower() not in _NO,
                sigma_mm=float(sigma) if sigma else None,
                covariance=cov,
                note=cell(row, "note"),
            ))
        except ValueError as e:
            raise ValueError(f"row {k}: {e}") from None
    return out


def read_photogrammetry_csv(path: str | Path, *, units: str = "mm") -> list[PhotoPoint]:
    """:func:`parse_photogrammetry_text` of a CSV / TSV file."""
    return parse_photogrammetry_text(Path(path).read_text(encoding="utf-8-sig"), units=units)
