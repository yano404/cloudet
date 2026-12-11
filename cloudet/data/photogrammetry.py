"""Photogrammetry point and match files, and their domain values."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.data.table_input import enabled_cell, finite_number, named_cells, table_columns, text_table_rows
from cloudet.data.constants import (
    PHOTO_SAME_POINT_MM as SAME_POINT_MM,
    TWO_NAMES_MM,
)
from cloudet.core.se3 import transform_similarity_rows
from cloudet.data.files import read_bytes
from cloudet.data.formats import MATCHES, PHOTOGRAMMETRY, load_payload, store_payload



PHOTOGRAMMETRY_VERSION = 1


PHOTOGRAMMETRY_FILE = "photogrammetry.json"
_NO_TEXT_POINTS = "The table contains no photogrammetry points."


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


def save_photogrammetry(root: str | Path, points: PhotoSet, *, edits: list | None = None, inputs=()) -> Path:
    """Write ``registration/photogrammetry.json`` (mm, atomic); return its path. ``edits``: the hand edits of the
    points (the table's record: when, the value before; not read by the adjustment), kept in the file."""
    doc: dict = {"version": PHOTOGRAMMETRY_VERSION, "units": "mm"}
    if points.sigma_mm is not None:
        doc["sigma_mm"] = float(points.sigma_mm)
    doc["points"] = [_point_to_json(p) for p in points.points]
    if edits:
        doc["edits"] = list(edits)
    return store_payload(photogrammetry_path(root), PHOTOGRAMMETRY, doc, root=root, inputs=inputs,
                         backup_previous=True)


def load_photogrammetry(root: str | Path) -> PhotoSet | None:
    """Read ``registration/photogrammetry.json`` (coordinates in mm); ``None`` if absent."""
    path = photogrammetry_path(root)
    try:
        doc = load_payload(path, PHOTOGRAMMETRY)
    except FileNotFoundError:
        return None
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


_COLUMNS = {
    "name": ("name", "point", "point_name", "point_label", "point_id", "label", "id", "target", "target_name",
             "target_id", "marker", "marker_name"),
    "x": ("x", "x_mm"),
    "y": ("y", "y_mm"),
    "z": ("z", "z_mm"),
    "sigma_mm": ("sigma_mm", "sigma", "s", "std", "sd"),
    "sx": ("sx", "sigma_x", "σx", "σ_x", "std_x", "sd_x", "stdev_x", "stddev_x", "x_sigma", "x_std", "sx_mm"),
    "sy": ("sy", "sigma_y", "σy", "σ_y", "std_y", "sd_y", "stdev_y", "stddev_y", "y_sigma", "y_std", "sy_mm"),
    "sz": ("sz", "sigma_z", "σz", "σ_z", "std_z", "sd_z", "stdev_z", "stddev_z", "z_sigma", "z_std", "sz_mm"),
    "use": ("use", "enabled"),
    "note": ("note", "comment"),
}


_NO = {"0", "no", "n", "false", "f", "off"}
_YES = {"1", "yes", "y", "true", "t", "on"}


def photo_use(text: str, *, editing: bool = False) -> bool:
    """Interpret a photo table's use flag with the input's accepted words."""
    return enabled_cell(str(text), false_words=_NO, true_words=_YES if editing else None)


def _norm_header(h: str) -> str:
    """``" Sigma X (mm)"`` → ``"sigma_x"``: lower case, brackets and their contents
    dropped, spaces, dots and hyphens as one ``_``."""
    h = re.sub(r"[\(\[\{][^)\]\}]*[\)\]\}]", " ", h.strip().lower())
    return re.sub(r"[\s_.\-]+", "_", h.strip()).strip("_")


def _is_number(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def parse_photogrammetry_text(text: str, *, units: str = "mm") -> list[PhotoPoint]:
    """Points from CSV / TSV / pasted text: ``name, x, y, z`` and optionally
    ``sigma_mm`` (or ``sx, sy, sz``), ``use``, ``note``, by header (matched
    after :func:`_norm_header`, with the aliases in ``_COLUMNS``). Without a
    header the columns are ``name, x, y, z``. Coordinates are in ``units``
    (read in mm); sigmas in mm."""
    unit = _unit_mm(units)
    rows = text_table_rows(text.lstrip("\ufeff").strip(), separators=("\t", ","))
    if not rows:
        raise ValueError(_NO_TEXT_POINTS)
    if len(rows[0]) >= 4 and _is_number(rows[0][1]):
        cols = {"name": 0, "x": 1, "y": 2, "z": 3}
        body = rows
    else:
        cols = table_columns(rows[0], _COLUMNS, normalize=_norm_header)
        missing = [k for k in ("name", "x", "y", "z") if k not in cols]
        if missing:
            found = ", ".join(repr(c) for c in rows[0])
            accepted = "; ".join(f"{k}: {', '.join(_COLUMNS[k])}" for k in missing)
            raise ValueError(f"missing column(s): {', '.join(missing)}. Headers found: {found}. "
                             f"Accepted (case, spaces and units in brackets ignored): {accepted}")
        body = rows[1:]
    if not body:
        raise ValueError(_NO_TEXT_POINTS)

    out = []
    for number, row in enumerate(body, start=1):
        try:
            out.append(photo_point_from_cells(named_cells(row, cols), unit=unit))
        except ValueError as error:
            raise ValueError(f"row {number}: {error}") from None
    return out


def photo_point_from_cells(row: dict, *, unit: float = 1.0, editing: bool = False, retained_covariance=None) -> PhotoPoint:
    """Read one row of photo coordinates and uncertainty from named cells."""
    name = row.get("name", "").strip()
    if editing and not name:
        raise ValueError("no name")
    number = finite_number if editing else float
    try:
        xyz = tuple(number(row.get(key, "")) * unit for key in ("x", "y", "z"))
    except ValueError:
        if not editing:
            raise
        raise ValueError(f"{name}: a coordinate is not a number") from None
    sigma, covariance = _photo_cell_uncertainty(row, name, editing, retained_covariance)
    text = row.get("use", "")
    try:
        use = photo_use(text, editing=editing)
    except ValueError:
        raise ValueError(f"{name}: use is {text!r} (true or false)") from None
    return PhotoPoint(name, xyz, use=use, sigma_mm=sigma, covariance=covariance, note=row.get("note", ""))


def _photo_cell_uncertainty(row, name, editing, retained_covariance):
    axes = [row.get(key, "").strip() for key in ("sx", "sy", "sz")]
    sigma = row.get("sigma_mm", "")
    if editing and any(axes) and not all(axes):
        raise ValueError(f"{name}: σ given for some axes only")
    if not all(axes):
        return (float(sigma) if sigma else None), None
    try:
        values = [float(axis) for axis in axes]
    except ValueError:
        if not editing:
            raise
        raise ValueError(f"{name}: σ is not a number") from None
    if editing:
        if min(values) <= 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"{name}: σ must be more than 0")
        if retained_covariance is not None:
            return None, retained_covariance
        if len(set(values)) == 1:
            return values[0], None
    return (float(sigma) if sigma else None), tuple(
        tuple(value ** 2 if row_index == axis else 0.0 for axis, value in enumerate(values))
        for row_index in range(3)
    )


def read_photogrammetry_csv(path: str | Path, *, units: str = "mm") -> list[PhotoPoint]:
    """:func:`parse_photogrammetry_text` of a CSV / TSV file (UTF-8, with or without BOM).
    The GUI's Import CSV… and ``cloudet photogrammetry import`` both read through this."""
    return parse_photogrammetry_text(read_bytes(path).decode("utf-8-sig"), units=units)


def photogrammetry_warnings(points: list[PhotoPoint], *, same_point_mm: float = TWO_NAMES_MM) -> list[str]:
    """Warnings about read points (the read goes on): pairs closer than
    ``same_point_mm``, most likely one point under two names."""
    if len(points) < 2:
        return []
    from scipy.spatial import cKDTree

    xyz = np.array([p.xyz for p in points], dtype=np.float64)
    out = []
    for i, j in sorted(cKDTree(xyz).query_pairs(same_point_mm)):
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        out.append(f"{points[i].name} and {points[j].name} are {d:.2f} mm apart: one point under two names? "
                   "(exclude one before matching)")
    return out


def describe_photogrammetry(points: list[PhotoPoint], *, units: str | None = None,
                            default_sigma_mm: float | None = None) -> list[str]:
    """What was read, for the GUI and the CLI alike: the number of points, how
    many have a sigma of their own (the others take the default), and the
    warnings of :func:`photogrammetry_warnings`, one per line (``"warning: …"``)."""
    n = len(points)
    own = sum(1 for p in points if p.sigma_mm is not None or p.covariance is not None)
    head = f"{n} points" + (f" ({units})" if units else "")
    if own == n:
        head += ", all with their own sigma"
    else:
        dflt = f"the default sigma ({default_sigma_mm:g} mm)" if default_sigma_mm is not None else "the default sigma"
        head += f", {own} with their own sigma; {n - own} take {dflt}"
    return [head] + [f"warning: {w}" for w in photogrammetry_warnings(points)]


@dataclass(frozen=True)
class Similarity:
    """``x_common = scale * rotation @ x_photo + translation``."""

    rotation: np.ndarray
    translation: np.ndarray
    scale: float = 1.0

    def apply(self, x) -> np.ndarray:
        return transform_similarity_rows(self, x)

    def inverse(self) -> "Similarity":
        Rt = self.rotation.T
        return Similarity(Rt, -(Rt @ self.translation) / self.scale, 1.0 / self.scale)

    def __eq__(self, other) -> bool:  # arrays: compare by value
        return (isinstance(other, Similarity) and np.array_equal(self.rotation, other.rotation)
                and np.array_equal(self.translation, other.translation) and self.scale == other.scale)


MATCHES_VERSION = 1


MATCHES_FILE = "photogrammetry_matches.json"


@dataclass(frozen=True)
class MatchPair:
    """Photogrammetry point ``photo`` (at ``photo_xyz`` when matched: a pair
    is for that point, not for whatever later carries its name) is LLP
    sticker ``marker``. ``fixed``: given by hand, kept by every matching;
    ``excluded``: not used (its point and sticker stay unmatched); both
    independent, so a fixed pair excluded and used again is still fixed.
    ``note``: why it was fixed or excluded by hand; kept by every matching."""

    photo: str
    marker: str
    photo_xyz: tuple[float, float, float] | None = None
    distance_mm: float | None = None
    fixed: bool = False
    excluded: bool = False
    note: str = ""

    @property
    def state(self) -> str:
        return "excluded" if self.excluded else "fixed" if self.fixed else "auto"


@dataclass
class MatchResult:
    """Which photogrammetry point is which sticker, and the similarity
    (photogrammetry frame → common frame) of the used pairs."""

    similarity: Similarity
    pairs: list[MatchPair]
    tolerance_mm: float
    fixed_scale: bool = False
    unmatched_photo: list[str] = field(default_factory=list)
    unmatched_markers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    best_matches: int = 0
    second_matches: int = 0
    # every change made by hand, appended, never rewritten ({"at", "op", "photo", "marker", "before", "reason"});
    # every matching carries it over (a pair's note says only why it is as it is now)
    edits: list = field(default_factory=list)

    def __post_init__(self) -> None:
        """One point, one sticker: a result that breaks it is never made (nor written)."""
        seen_p: set[str] = set()
        seen_m: set[str] = set()
        for p in self.used_pairs():
            if p.photo in seen_p:
                raise ValueError(f"point {p.photo} is paired twice")
            if p.marker in seen_m:
                raise ValueError(f"sticker {p.marker} is paired twice")
            seen_p.add(p.photo)
            seen_m.add(p.marker)

    def used_pairs(self) -> list[MatchPair]:
        return [p for p in self.pairs if not p.excluded]

    @property
    def rms_mm(self) -> float:
        d = [p.distance_mm for p in self.used_pairs() if p.distance_mm is not None]
        return float(np.sqrt(np.mean(np.square(d)))) if d else float("nan")

    @property
    def max_mm(self) -> float:
        d = [p.distance_mm for p in self.used_pairs() if p.distance_mm is not None]
        return float(max(d)) if d else float("nan")


def photo_coordinate_tuple(coordinates) -> tuple[float, float, float]:
    """Convert a photogrammetry point to coordinates for the record."""
    return tuple(float(value) for value in coordinates)


def matches_path(root: str | Path) -> Path:
    """``<root>/registration/photogrammetry_matches.json``."""
    return Path(root) / "registration" / MATCHES_FILE


def save_matches(root: str | Path, res: MatchResult, *, inputs=()) -> Path:
    """Write ``registration/photogrammetry_matches.json`` (atomic). Edit a
    pair's ``state`` by hand (``fixed`` / ``excluded``); matching again keeps it."""
    S = res.similarity
    doc = {
        "version": MATCHES_VERSION,
        "units": "mm",
        "tolerance_mm": float(res.tolerance_mm),
        "fixed_scale": bool(res.fixed_scale),
        "similarity": {"rotation": [[float(v) for v in row] for row in S.rotation],
                       "translation": [float(v) for v in S.translation], "scale": float(S.scale)},
        "matches": {"best": int(res.best_matches), "second": int(res.second_matches),
                    "rms_mm": None if not np.isfinite(res.rms_mm) else round(res.rms_mm, 6),
                    "max_mm": None if not np.isfinite(res.max_mm) else round(res.max_mm, 6)},
        "pairs": [{"photo": p.photo, "marker": p.marker,
                   **({"photo_xyz": list(p.photo_xyz)} if p.photo_xyz is not None else {}),
                   **({"distance_mm": p.distance_mm} if p.distance_mm is not None else {}),
                   **({"fixed": True} if p.fixed else {}), **({"excluded": True} if p.excluded else {}),
                   **({"note": p.note} if p.note else {})}
                  for p in res.pairs],
        "unmatched_photo": list(res.unmatched_photo),
        "unmatched_markers": list(res.unmatched_markers),
        "warnings": list(res.warnings),
        **({"edits": [dict(e) for e in res.edits]} if res.edits else {}),
    }
    return store_payload(matches_path(root), MATCHES, doc, root=root, inputs=inputs)


def load_matches(root: str | Path) -> MatchResult | None:
    """Read ``registration/photogrammetry_matches.json``; ``None`` if absent."""
    path = matches_path(root)
    try:
        doc = load_payload(path, MATCHES)
    except FileNotFoundError:
        return None
    try:
        if int(doc.get("version", 1)) > MATCHES_VERSION:
            raise ValueError(f"unsupported version {doc.get('version')}")
        sim = doc["similarity"]
        S = Similarity(np.asarray(sim["rotation"], dtype=np.float64), np.asarray(sim["translation"], dtype=np.float64),
                       float(sim.get("scale", 1.0)))
        pairs = [MatchPair(str(d["photo"]), str(d["marker"]),
                           None if d.get("photo_xyz") is None else photo_coordinate_tuple(d["photo_xyz"]), d.get("distance_mm"),
                           fixed=bool(d.get("fixed", False)), excluded=bool(d.get("excluded", False)),
                           note=str(d.get("note", "")))
                 for d in doc.get("pairs", [])]
        m = doc.get("matches", {})
        return MatchResult(
            similarity=S, pairs=pairs, tolerance_mm=float(doc.get("tolerance_mm", 2.0)),
            fixed_scale=bool(doc.get("fixed_scale", False)),
            unmatched_photo=list(doc.get("unmatched_photo", [])), unmatched_markers=list(doc.get("unmatched_markers", [])),
            warnings=list(doc.get("warnings", [])), best_matches=int(m.get("best", 0)), second_matches=int(m.get("second", 0)),
            edits=[dict(e) for e in doc.get("edits") or []],
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: {e}") from None


def checked_pairs(points: PhotoSet, matches: MatchResult, markers) -> list[tuple[PhotoPoint, str, str]]:
    """``(point, sticker, point name)`` of every used pair, checked against
    the points and stickers as they are now. A pair whose point is gone, not
    used or not where it was matched (re-imported, renumbered), or whose
    sticker is no longer a used sticker, raises ValueError (Match again):
    every reader of the matches goes through this, so none uses pairs that
    now mean other points."""
    stickers = set() if markers is None else {o.marker for o in markers.used() if o.kind == "sticker"}
    rows, problems = [], []
    for p in matches.used_pairs():
        pt = points.get(p.photo)
        if pt is None:
            problems.append(f"{p.photo}–{p.marker}: point {p.photo} is not in photogrammetry.json")
        elif not pt.use:
            problems.append(f"{p.photo}–{p.marker}: point {p.photo} is not used")
        elif p.photo_xyz is not None and np.max(np.abs(np.asarray(pt.xyz) - p.photo_xyz)) > SAME_POINT_MM:
            problems.append(f"{p.photo}–{p.marker}: point {p.photo} is not the point it was matched for")
        elif p.marker not in stickers:
            problems.append(f"{p.photo}–{p.marker}: sticker {p.marker} is not a used sticker of markers.json")
        else:
            rows.append((pt, p.marker, p.photo))
    if problems:
        raise ValueError(
            f"the photogrammetry matches no longer fit the points or the stickers ({len(problems)} pair(s): "
            + "; ".join(problems[:5]) + (" …" if len(problems) > 5 else "")
            + "). Match again (or exclude those pairs, or turn Use photogrammetry off)"
        )
    return rows
