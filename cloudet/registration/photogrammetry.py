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
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.registration.se3 import transform_point, transform_similarity_rows
from cloudet.project.rules import PHOTO_MATCH_MM
from cloudet.project.formats import MATCHES, PHOTOGRAMMETRY, load_payload, store_payload
from cloudet.project.files import capture_reads, read_bytes
from cloudet.project.records import record_inputs

__all__ = [
    "checked_pairs",
    "excluded_groups",
    "photo_group",
    "PHOTOGRAMMETRY_VERSION",
    "UNITS",
    "LLP_POINT_SIGMA_MM",
    "MatchPair",
    "MatchResult",
    "PhotoPoint",
    "PhotoSet",
    "Similarity",
    "fit_similarity",
    "llp_sticker_points",
    "load_matches",
    "load_photogrammetry",
    "match_auto",
    "match_from_pairs",
    "match_project",
    "matches_path",
    "photogrammetry_observations",
    "parse_photogrammetry_text",
    "photogrammetry_warnings",
    "describe_photogrammetry",
    "TWO_NAMES_MM",
    "photogrammetry_path",
    "read_photogrammetry_csv",
    "save_matches",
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


def save_photogrammetry(root: str | Path, points: PhotoSet, *, edits: list | None = None, inputs=()) -> Path:
    """Write ``registration/photogrammetry.json`` (mm, atomic); return its path. ``edits``: the hand edits of the
    points (the table's record: when, the value before; not read by the adjustment), kept in the file."""
    doc: dict = {"version": PHOTOGRAMMETRY_VERSION, "units": "mm"}
    if points.sigma_mm is not None:
        doc["sigma_mm"] = float(points.sigma_mm)
    doc["points"] = [_point_to_json(p) for p in points.points]
    if edits:
        doc["edits"] = list(edits)
    return store_payload(photogrammetry_path(root), PHOTOGRAMMETRY, doc, root=root, inputs=inputs)


def load_photogrammetry(root: str | Path) -> PhotoSet | None:
    """Read ``registration/photogrammetry.json`` (coordinates in mm); ``None`` if absent."""
    path = photogrammetry_path(root)
    if not path.is_file():
        return None
    doc = load_payload(path, PHOTOGRAMMETRY)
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

# Accepted headers, after normalising (see _norm_header): lower case, units in
# brackets dropped, spaces and hyphens as "_". "dx" is not a sigma: in point
# lists it often means a coordinate difference.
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

# Two points closer than this are taken for one point under two names.
TWO_NAMES_MM = 1.0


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
    sample = text.lstrip("\ufeff").strip()
    if not sample:
        return []
    delim = "\t" if "\t" in sample.splitlines()[0] else ","
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(sample), delimiter=delim) if any(c.strip() for c in r)]
    if len(rows[0]) >= 4 and _is_number(rows[0][1]):
        cols = {"name": 0, "x": 1, "y": 2, "z": 3}
        body = rows
    else:
        head = [_norm_header(c) for c in rows[0]]
        cols = {}
        for key, names in _COLUMNS.items():
            for i, h in enumerate(head):
                if h in names and i not in cols.values():
                    cols[key] = i
                    break
        missing = [k for k in ("name", "x", "y", "z") if k not in cols]
        if missing:
            found = ", ".join(repr(c) for c in rows[0])
            accepted = "; ".join(f"{k}: {', '.join(_COLUMNS[k])}" for k in missing)
            raise ValueError(f"missing column(s): {', '.join(missing)}. Headers found: {found}. "
                             f"Accepted (case, spaces and units in brackets ignored): {accepted}")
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


# --- the LLP stickers in the common frame ------------------------------------


def llp_sticker_points(markers, transforms: dict) -> dict[str, np.ndarray]:
    """``{sticker name: xyz}`` in the common frame: each used sticker
    observation moved by its scan's transform (``x_common = T @ x``), the
    observations of one sticker averaged. Scans without a transform are left out."""
    acc: dict[str, list[np.ndarray]] = {}
    for o in markers.observations:
        if o.kind != "sticker" or not o.use or o.scan not in transforms:
            continue
        T = np.asarray(transforms[o.scan], dtype=np.float64)
        acc.setdefault(o.marker, []).append(transform_point(T, np.asarray(o.xyz, dtype=np.float64)))
    return {m: np.mean(v, axis=0) for m, v in acc.items()}


# --- similarity transforms ---------------------------------------------------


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


def fit_similarity(src: np.ndarray, dst: np.ndarray, *, fixed_scale: bool = False) -> Similarity:
    """Least-squares ``dst ≈ s R src + t`` (Umeyama); ``fixed_scale``: s = 1."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    if len(src) < 3:
        raise ValueError("a similarity needs at least 3 point pairs")
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    spread = np.linalg.svd(a, compute_uv=False)
    if spread[0] <= 0 or spread[1] < 1e-3 * spread[0]:
        raise ValueError("the points are (nearly) in a line: their rotation is not determined")
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    var = float(np.sum(a * a))
    s = 1.0 if fixed_scale or var <= 0 else float(np.sum(S * np.diag(D)) / var)
    return Similarity(R, md - s * R @ ms, s)


# --- matching ----------------------------------------------------------------

MATCHES_VERSION = 1
MATCHES_FILE = "photogrammetry_matches.json"
# a pair this close to the limit (share of it), or a point left out this close, is warned
NEAR_LIMIT = 0.7
# a second overlay with this share of the best one's matches: the layout may be symmetric
SYMMETRY_SHARE = 0.8
# a point whose coordinates moved by more than this (mm) is not the point a pair was made for
SAME_POINT_MM = 1e-6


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


def _triangles(P: np.ndarray, k: int):
    """Triangles of each point with pairs of its ``k`` nearest neighbours:
    ``(i, j, l)`` index triples, the vertices ordered by the length of the
    side opposite them (shortest first), and the sorted side lengths."""
    from scipy.spatial import cKDTree

    if len(P) < 3:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    _, nn = cKDTree(P).query(P, k=min(k + 1, len(P)))
    tris = set()
    for i, row in enumerate(nn):
        nb = [int(j) for j in row[1:]]
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                tris.add(tuple(sorted((i, nb[a], nb[b]))))
    T = np.array(sorted(tris), dtype=np.int64).reshape(-1, 3)
    # side opposite each vertex
    opp = np.stack([np.linalg.norm(P[T[:, 1]] - P[T[:, 2]], axis=1),
                    np.linalg.norm(P[T[:, 0]] - P[T[:, 2]], axis=1),
                    np.linalg.norm(P[T[:, 0]] - P[T[:, 1]], axis=1)], axis=1)
    order = np.argsort(opp, axis=1)
    return np.take_along_axis(T, order, axis=1), np.take_along_axis(opp, order, axis=1)


def _assign(A: np.ndarray, B: np.ndarray, S: Similarity, tol: float, free_a, free_b) -> list[tuple[int, int, float]]:
    """One-to-one ``(a, b, distance)`` of B (moved by S) to A within ``tol``,
    nearest first, among the free indices."""
    from scipy.spatial import cKDTree

    fa, fb = np.asarray(sorted(free_a), dtype=np.int64), np.asarray(sorted(free_b), dtype=np.int64)
    if not len(fa) or not len(fb):
        return []
    tree = cKDTree(A[fa])
    moved = S.apply(B[fb])
    cand = []
    for jb, nbrs in enumerate(tree.query_ball_point(moved, tol)):
        for ia in nbrs:
            cand.append((float(np.linalg.norm(A[fa[ia]] - moved[jb])), int(fa[ia]), int(fb[jb])))
    cand.sort()
    used_a, used_b, out = set(), set(), []
    for d, a, b in cand:
        if a not in used_a and b not in used_b:
            used_a.add(a)
            used_b.add(b)
            out.append((a, b, d))
    return out


def _refine(A, B, S, tol, free_a, free_b, fixed, fixed_scale, rounds=10):
    """Alternate one-to-one matching and the similarity of the matched (and fixed) pairs."""
    pairs = []
    for _ in range(rounds):
        pairs = _assign(A, B, S, tol, free_a, free_b)
        both = [(a, b) for a, b, _ in pairs] + list(fixed)
        if len(both) < 3:
            break
        new = fit_similarity(B[[b for _, b in both]], A[[a for a, _ in both]], fixed_scale=fixed_scale)
        if (np.allclose(new.rotation, S.rotation, atol=1e-12) and np.allclose(new.translation, S.translation, atol=1e-9)
                and abs(new.scale - S.scale) < 1e-12):
            S = new
            break
        S = new
    return S, _assign(A, B, S, tol, free_a, free_b)


def _hypotheses(A, B, tol_side, fixed_scale, k, max_hypotheses, seed):
    """Similarities from triangles of A and B whose side ratios (and, with a
    fixed scale, lengths) agree."""
    from scipy.spatial import cKDTree

    ta, la = _triangles(A, k)
    tb, lb = _triangles(B, k)
    if not len(ta) or not len(tb):
        return []

    def usable(L, scale_tol):
        c = L[:, 2]
        return ((L[:, 0] / c > 0.25) & ((L[:, 1] - L[:, 0]) > 2 * scale_tol)
                & ((L[:, 2] - L[:, 1]) > 2 * scale_tol))

    ka = usable(la, tol_side)
    # B's lengths are in its own units: its side tolerance in those units is
    # unknown before the scale is; use the same share of its longest side.
    rel = tol_side / np.median(la[:, 2])
    kb = usable(lb, rel * np.median(lb[:, 2]))
    ta, la, tb, lb = ta[ka], la[ka], tb[kb], lb[kb]
    if not len(ta) or not len(tb):
        return []
    da = la[:, :2] / la[:, 2:]
    db = lb[:, :2] / lb[:, 2:]
    radius = 3.0 * tol_side / la[:, 2]  # ratio error from the sides' error
    tree = cKDTree(db)
    cand = []
    for i, js in enumerate(tree.query_ball_point(da, radius)):
        for j in js:
            if fixed_scale and abs(la[i, 2] - lb[j, 2]) > 3.0 * tol_side:
                continue
            cand.append((i, j))
    rng = np.random.default_rng(seed)
    if len(cand) > max_hypotheses:
        cand = [cand[k] for k in rng.choice(len(cand), max_hypotheses, replace=False)]
    out = []
    for i, j in cand:
        try:
            S = fit_similarity(B[tb[j]], A[ta[i]], fixed_scale=fixed_scale)
        except ValueError:  # a flat triangle (a + b ≈ c) fixes no rotation
            continue
        if S.scale > 0 and np.all(np.linalg.norm(S.apply(B[tb[j]]) - A[ta[i]], axis=1) < 3.0 * tol_side):
            out.append(S)
    return out


def _xyz(v) -> tuple[float, float, float]:
    return tuple(float(x) for x in v)


def _result(names_a, names_b, A, B, S, tol, pairs, fixed_pairs, kept, fixed_scale, best, second,
            notes=None, near_mm=None) -> MatchResult:
    """The result of a matching, with its warnings. ``kept``: pairs of the
    previous matches carried over as they are (excluded ones, and fixed
    ones that no longer resolve). ``notes``: (point, sticker) -> the note
    the previous matches gave that pair (kept on the same pair)."""
    from scipy.spatial import cKDTree

    notes = notes or {}
    out_pairs = [MatchPair(names_b[b], names_a[a], _xyz(B[b]), round(float(np.linalg.norm(S.apply(B[b]) - A[a])), 6),
                           fixed=True, note=notes.get((names_b[b], names_a[a]), "")) for a, b in fixed_pairs]
    out_pairs += [MatchPair(names_b[b], names_a[a], _xyz(B[b]), round(d, 6),
                            note=notes.get((names_b[b], names_a[a]), ""))
                  for a, b, d in sorted(pairs, key=lambda t: names_b[t[1]])]
    out_pairs += list(kept)
    matched_a = {a for a, _, _ in pairs} | {a for a, _ in fixed_pairs}
    matched_b = {b for _, b, _ in pairs} | {b for _, b in fixed_pairs}
    held_a = {p.marker for p in kept}
    held_b = {p.photo for p in kept}
    left_a = [i for i in range(len(A)) if i not in matched_a and names_a[i] not in held_a]
    left_b = [j for j in range(len(B)) if j not in matched_b and names_b[j] not in held_b]
    near = tol * NEAR_LIMIT if near_mm is None else near_mm
    warnings = []
    for p in kept:
        if not p.excluded:
            warnings.append(f"{p.photo}–{p.marker} (fixed): {_unresolved_why(p, names_a, names_b, B)}; "
                            "exclude it or fix it to another sticker")
    for p in out_pairs:
        if not p.excluded and p.distance_mm is not None and p.distance_mm > near:
            warnings.append(f"{p.photo}–{p.marker}: {p.distance_mm:.2f} mm apart, near the limit {tol:g} mm")
    if left_a and left_b:
        tree = cKDTree(A[left_a])
        d, ia = tree.query(S.apply(B[left_b]))
        for jb, (dist, i) in enumerate(zip(d, ia)):
            if dist <= tol / NEAR_LIMIT:
                warnings.append(f"{names_b[left_b[jb]]} (not matched): {names_a[left_a[i]]} is {dist:.2f} mm away, "
                                f"just beyond the limit {tol:g} mm")
    if second >= SYMMETRY_SHARE * best and best > 0:
        warnings.append(f"the layout may be symmetric: another overlay matches {second} points against {best} "
                        "(check the pairs, or give 3 pairs by hand)")
    return MatchResult(
        similarity=S, pairs=out_pairs, tolerance_mm=tol, fixed_scale=fixed_scale,
        unmatched_photo=sorted(names_b[j] for j in left_b), unmatched_markers=sorted(names_a[i] for i in left_a),
        warnings=warnings, best_matches=best, second_matches=second,
    )


def _unresolved_why(p: MatchPair, names_a, names_b, B) -> str:
    if p.photo not in names_b:
        return f"point {p.photo} not found"
    if p.marker not in names_a:
        return f"sticker {p.marker} not found"
    xyz = B[names_b.index(p.photo)]
    return f"point {p.photo} is not where it was ({np.linalg.norm(xyz - np.asarray(p.photo_xyz)):.3f} mm off)"


def _resolves(p: MatchPair, llp: dict, photo: dict) -> bool:
    """The pair's point and sticker are there, and the point is the one it was made for."""
    if p.marker not in llp or p.photo not in photo:
        return False
    return p.photo_xyz is None or np.max(np.abs(np.asarray(photo[p.photo]) - p.photo_xyz)) <= SAME_POINT_MM


def _split_previous(previous: MatchResult | None, llp, photo):
    """``(fixed pairs to use, pairs carried over as they are)`` of the previous
    matches: excluded pairs, and fixed ones that no longer resolve (shown,
    never dropped)."""
    fixed, kept = [], []
    for p in previous.pairs if previous else []:
        if p.excluded:
            kept.append(p)
        elif p.fixed:
            (fixed if _resolves(p, llp, photo) else kept).append(p)
    return fixed, kept


def match_auto(
    llp: dict,
    photo: dict,
    *,
    tolerance_mm: float = PHOTO_MATCH_MM,
    sigma_mm: float = 0.3,
    fixed_scale: bool = False,
    previous: MatchResult | None = None,
    neighbours: int = 7,
    max_hypotheses: int = 4000,
    seed: int = 0,
    near_mm: float | None = None,
) -> MatchResult:
    """Match photogrammetry points to LLP stickers by their layout alone.

    ``llp``: ``{sticker: xyz}`` in the common frame (mm, see
    :func:`llp_sticker_points`); ``photo``: ``{point: xyz}`` in the
    photogrammetry frame. Triangles of near points whose side ratios agree
    (within what ``sigma_mm`` per point on both sides allows) give
    similarity hypotheses; the one that brings most points within
    ``tolerance_mm`` wins (RANSAC), is refitted on all of them, and every
    point is paired one-to-one with the nearest sticker within
    ``tolerance_mm``. ``fixed_scale``: scale 1 (the same units on both
    sides). ``previous``: its ``fixed`` pairs are kept and its ``excluded``
    ones stay out. A second overlay nearly as good is warned (symmetry).
    """
    names_a, names_b = list(llp), list(photo)
    A = np.array([llp[n] for n in names_a], dtype=np.float64).reshape(-1, 3)
    B = np.array([photo[n] for n in names_b], dtype=np.float64).reshape(-1, 3)
    ia, ib = {n: i for i, n in enumerate(names_a)}, {n: j for j, n in enumerate(names_b)}
    fixed, kept = _split_previous(previous, llp, photo)
    fixed_idx = [(ia[p.marker], ib[p.photo]) for p in fixed]
    free_a = set(range(len(A))) - {a for a, _ in fixed_idx} - {ia[p.marker] for p in kept if p.marker in ia}
    free_b = set(range(len(B))) - {b for _, b in fixed_idx} - {ib[p.photo] for p in kept if p.photo in ib}
    tol_side = float(np.sqrt(2.0) * sigma_mm)

    scored = []
    for S in _hypotheses(A, B, tol_side, fixed_scale, neighbours, max_hypotheses, seed):
        hits = _assign(A, B, S, tolerance_mm, free_a, free_b)
        scored.append((len(hits), S, frozenset((a, b) for a, b, _ in hits)))
    if not scored:
        raise ValueError("no layout match found (too few points, or triangles too regular); give 3 pairs by hand")
    scored.sort(key=lambda t: -t[0])
    best_n, best_S, best_set = scored[0]
    # Another overlay: most of its pairs contradict the best one's (a point
    # on another sticker). One that fits only part of the layout with the
    # same pairs is the same overlay, not a rival.
    best_of_b = {b: a for a, b in best_set}
    best_of_a = {a: b for a, b in best_set}
    second = 0
    for n, _S, hit in scored[1:]:
        conflicts = sum(1 for a, b in hit
                        if (b in best_of_b and best_of_b[b] != a) or (a in best_of_a and best_of_a[a] != b))
        if conflicts > 0.5 * max(n, 1):
            second = n
            break
    if best_n < 3:
        raise ValueError(f"no layout match found (best overlay matches {best_n} points); give 3 pairs by hand")
    S, pairs = _refine(A, B, best_S, tolerance_mm, free_a, free_b, fixed_idx, fixed_scale)
    res = _result(names_a, names_b, A, B, S, tolerance_mm, pairs, fixed_idx, kept, fixed_scale,
                  len(pairs) + len(fixed_idx), second, _notes(previous), near_mm)
    res.edits = list(previous.edits) if previous else []
    return res


def match_from_pairs(
    llp: dict,
    photo: dict,
    pairs,
    *,
    tolerance_mm: float = PHOTO_MATCH_MM,
    fixed_scale: bool = False,
    previous: MatchResult | None = None,
    near_mm: float | None = None,
) -> MatchResult:
    """Match from ``pairs`` given by hand (``(sticker, point)``, at least 3):
    their similarity, then every other point paired as in :func:`match_auto`.
    The given pairs are ``fixed``."""
    pairs = list(dict.fromkeys(tuple(p) for p in pairs))
    if len(pairs) < 3:
        raise ValueError("give at least 3 pairs (sticker, photogrammetry point)")
    for k in (0, 1):
        names = [p[k] for p in pairs]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"{'sticker' if k == 0 else 'point'} {', '.join(twice)} given twice")
    for m, p in pairs:
        if m not in llp:
            raise ValueError(f"no sticker {m!r} in the registered stickers")
        if p not in photo:
            raise ValueError(f"no photogrammetry point {p!r}")
    names_a, names_b = list(llp), list(photo)
    A = np.array([llp[n] for n in names_a], dtype=np.float64).reshape(-1, 3)
    B = np.array([photo[n] for n in names_b], dtype=np.float64).reshape(-1, 3)
    ia, ib = {n: i for i, n in enumerate(names_a)}, {n: j for j, n in enumerate(names_b)}
    given_p, given_m = {p for _, p in pairs}, {m for m, _ in pairs}
    _, kept = _split_previous(previous, llp, photo)
    # the hand-given pairs replace what the previous matches said about their points and stickers
    kept = [p for p in kept if p.photo not in given_p and p.marker not in given_m]
    fixed_idx = [(ia[m], ib[p]) for m, p in pairs]
    S = fit_similarity(B[[b for _, b in fixed_idx]], A[[a for a, _ in fixed_idx]], fixed_scale=fixed_scale)
    free_a = set(range(len(A))) - {a for a, _ in fixed_idx} - {ia[p.marker] for p in kept if p.marker in ia}
    free_b = set(range(len(B))) - {b for _, b in fixed_idx} - {ib[p.photo] for p in kept if p.photo in ib}
    S, found = _refine(A, B, S, tolerance_mm, free_a, free_b, fixed_idx, fixed_scale)
    res = _result(names_a, names_b, A, B, S, tolerance_mm, found, fixed_idx, kept, fixed_scale,
                  len(found) + len(fixed_idx), 0, _notes(previous), near_mm)
    res.edits = list(previous.edits) if previous else []
    return res


def _notes(previous: MatchResult | None) -> dict:
    return {(p.photo, p.marker): p.note for p in (previous.pairs if previous else []) if p.note}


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
    if not path.is_file():
        return None
    doc = load_payload(path, MATCHES)
    try:
        if int(doc.get("version", 1)) > MATCHES_VERSION:
            raise ValueError(f"unsupported version {doc.get('version')}")
        sim = doc["similarity"]
        S = Similarity(np.asarray(sim["rotation"], dtype=np.float64), np.asarray(sim["translation"], dtype=np.float64),
                       float(sim.get("scale", 1.0)))
        pairs = [MatchPair(str(d["photo"]), str(d["marker"]),
                           None if d.get("photo_xyz") is None else _xyz(d["photo_xyz"]), d.get("distance_mm"),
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


# --- a project ---------------------------------------------------------------


# Noise of a registered sticker position (one point per sticker), for the matching's triangles.
LLP_POINT_SIGMA_MM = 0.2


def match_project(root: str | Path, params, *, pairs=None, near_mm=None, save=True) -> MatchResult:
    """Match the project's photogrammetry points to its stickers and save
    ``photogrammetry_matches.json``.

    The stickers are taken in the common frame of the last adjustment
    (``transforms.json``). ``pairs``: at least 3 ``(sticker, point)`` given
    by hand (:func:`match_from_pairs`), else automatic. Pairs fixed or
    excluded in the previous matches are kept. ``params``:
    :class:`cloudet.project.store.RegistrationParams`.
    """
    from cloudet.registration.markers import load_markers
    from cloudet.registration.run import load_transforms

    with capture_reads() as records:
        points = load_photogrammetry(root)
        if points is None or not points.used():
            raise ValueError("no photogrammetry points (import them first)")
        transforms = load_transforms(root)
        if not transforms:
            raise ValueError("no registration yet: Adjust first (the stickers are matched in its common frame)")
        markers = load_markers(root)
        llp = {} if markers is None else llp_sticker_points(markers, transforms)
        if len(llp) < 3:
            raise ValueError(f"only {len(llp)} registered sticker(s); at least 3 are needed")
        photo = {p.name: np.asarray(p.xyz) for p in points.used()}
        previous = load_matches(root)
    kw = dict(tolerance_mm=float(params.photogrammetry_match_mm), fixed_scale=bool(params.photogrammetry_fixed_scale),
              previous=previous, near_mm=near_mm)
    if pairs:
        res = match_from_pairs(llp, photo, pairs, **kw)
    else:  # triangles' sides: the photogrammetry noise and the stickers' (≈ 0.2 mm per point)
        res = match_auto(llp, photo, sigma_mm=float(np.hypot(params.photogrammetry_sigma_mm, LLP_POINT_SIGMA_MM)), **kw)
    if save:
        save_matches(root, res, inputs=record_inputs(root, records))
    return res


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


def photo_group(name: str) -> str:
    """A photogrammetry point's detector: its name's head less the trailing number and the face letter
    (ZBOXU11 → ZBOX, ZBL1D21 → ZBL1); a name of another form is its own group."""
    import re

    m = re.match(r"^([A-Za-z]+\d*[A-Za-z]+?)\d+$", str(name))
    return str(name) if m is None else m.group(1)[:-1]


def excluded_groups(params) -> set[str]:
    """The detectors left out (``params.photogrammetry_exclude``, or that text itself)."""
    text = params if isinstance(params, str) else str(params.photogrammetry_exclude or "")
    return {g.strip() for g in text.split(",") if g.strip()}


def photogrammetry_observations(root: str | Path, params, markers):
    """The adjustment's photogrammetry observations
    (:class:`cloudet.registration.adjust.PhotoObservations`) from the
    project's points and matches, or None (not used, no files, or every pair
    excluded). A used pair whose point is gone, not used or not where it was
    matched (re-imported, renumbered), or whose sticker is no longer a used
    sticker, is not silently dropped: ValueError, Match again. Points
    without a sigma get the file's, else ``params.photogrammetry_sigma_mm``."""
    from cloudet.registration.adjust import PhotoObservations

    if not params.use_photogrammetry:
        return None
    points, matches = load_photogrammetry(root), load_matches(root)
    if points is None or matches is None:
        return None
    rows = checked_pairs(points, matches, markers)
    left_out = excluded_groups(params)
    if left_out:  # a detector's points left out of this adjustment (D88)
        rows = [r for r in rows if photo_group(r[2]) not in left_out]
    if not rows:
        return None
    C = np.zeros((3 * len(rows), 3 * len(rows)))
    for i, (pt, _m, _n) in enumerate(rows):
        C[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = points.covariance_of(pt, params.photogrammetry_sigma_mm)
    return PhotoObservations(
        names=tuple(n for _, _, n in rows), markers=tuple(m for _, m, _ in rows),
        xyz=np.array([pt.xyz for pt, _, _ in rows]), covariance=C,
        initial=matches.similarity, fixed_scale=bool(params.photogrammetry_fixed_scale),
    )
