"""``registration/markers.json``: marker (cone / target) observations.

One *observation* is "scan S measured marker M at xyz". Markers measured by
several scans are what ties those scans together. The marker's own position is
not stored: it is an unknown that registration estimates.

Layout::

    <project>/
      registration/
        markers.json

Format (version 3)::

    {
      "version": 3,
      "units": "mm",
      "sigma_mm": 0.03,
      "observations": [
        {"scan": "scan_1", "marker": "T4", "xyz": [-1107.102, 102.288, 76.871]},
        {"scan": "scan_2", "marker": "T4", "xyz": [-1107.086, 102.274, 76.874],
         "use": false, "note": "cone not seated"}
      ]
    }

* ``xyz`` is in the **same frame as that scan's point cloud file** (the frame
  the file was exported in), so a correction applied to a scan moves its cloud
  and its marker observations together. No matrix conversion is needed.
* ``sigma_mm``: optional default measurement noise per coordinate; an
  observation may override it. Omitted = estimated from the data later.
* ``use``: ``false`` keeps the row but leaves it out of registration.
* ``class``: kind of marker, ``"cone"`` (default; contact probe in a cone) or
  e.g. ``"sticker"`` (photogrammetry target fitted in the laser points).
  Each class gets its own variance factor in the adjustment.
* Stickers (version 3): ``xyz`` is the top of the sticker's silver dot, the
  point photogrammetry measures (it does not correct for the target's
  thickness). ``face_xyz`` is the dot's centre on the local face around the
  sticker, ``normal`` that face's unit normal and ``offset_mm`` (h_dot) the
  dot's height above it: ``xyz = face_xyz + offset_mm * normal`` (writing
  refuses a sticker where it does not hold; reading marks it not used). ``offset_n`` is the number of dot points the height is the
  median of, ``offset_sigma_mm`` its bootstrap scatter. Stickers without
  these fields have no silver-dot point: they are read with ``use = false``
  and a note, until a sticker export replaces them. A file of version 1 or 2
  with stickers (their height was the black print's, or none) is refused on
  reading: ``cloudet migrate`` converts it (its stickers kept as not used).
* ``sigma_n_mm`` / ``sigma_t_mm`` (with ``normal``): noise along the normal
  and in the face, for stickers: the adjustment then weights the observation
  with the covariance ``sigma_n² n nᵀ + sigma_t² (I − n nᵀ)`` instead of
  ``sigma_mm``, with a variance class each (``markers:sticker:normal`` /
  ``markers:sticker:tangent``).
* ``xyz_detect`` (stickers): the same silver-dot point with Detect's
  centre instead of the rim fit's (Detect's step classification started at
  the rim centre, an independent centre): the face point moved in the face
  by the difference of the two centres; absent when Detect's centre is more
  than 1 mm from the rim fit's (another edge's). Not used by the adjustment; for
  comparing the two centre methods with photogrammetry
  (``cloudet photogrammetry <project> compare-centres``).
* ``fit_sigma_mm``: optional statistical scatter of the fit that produced
  ``xyz`` (e.g. a circle center bootstrap). For spotting bad fits only; it
  is **not** a weight (shared surface errors are not in it).

Observations can also be imported from CSV / pasted spreadsheet text with
:func:`parse_markers_text` / :func:`read_markers_csv`.
"""

from __future__ import annotations

import csv
import io
import math
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

from cloudet.data.files import project_writer, read_json
from cloudet.data.record_validation import validate_position_links
from cloudet.data.records import UnsupportedRecord, preserve_legacy_record
from cloudet.data.formats import MARKERS, load_payload, store_payload

__all__ = [
    "ChangedMeanwhile",
    "manual_digest",
    "manual_digest_now",
    "migrate_markers_doc",
    "DEFAULT_CLASS",
    "MARKERS_DIR",
    "MARKERS_FILE",
    "MARKERS_VERSION",
    "MarkerSet",
    "Observation",
    "load_markers",
    "markers_path",
    "COLUMN_ORDER",
    "parse_markers_text",
    "read_markers_csv",
    "save_markers",
]

MARKERS_DIR = "registration"
MARKERS_FILE = "markers.json"
MARKERS_VERSION = 3  # 3: a sticker's xyz is the top of its silver dot (2: of its black print; 1: the face)
DEFAULT_CLASS = "cone"
_CLASS_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")

_TRUE = {"1", "true", "yes", "y", "t", "on", "はい"}
_FALSE = {"0", "false", "no", "n", "f", "off", "いいえ", ""}


@dataclass(frozen=True)
class Observation:
    """Scan ``scan`` measured marker ``marker`` at ``xyz`` (mm, scan's frame)."""

    scan: str
    marker: str
    xyz: tuple[float, float, float]
    use: bool = True
    sigma_mm: float | None = None
    note: str = ""
    kind: str = DEFAULT_CLASS
    normal: tuple[float, float, float] | None = None
    offset_mm: float | None = None
    fit_sigma_mm: float | None = None
    face_xyz: tuple[float, float, float] | None = None
    offset_n: int | None = None
    offset_sigma_mm: float | None = None
    sigma_n_mm: float | None = None
    sigma_t_mm: float | None = None
    xyz_detect: tuple[float, float, float] | None = None
    position: str = ""
    source: str = ""
    position_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.scan, str) or not self.scan.strip():
            raise ValueError("observation needs a non-empty scan id")
        if not isinstance(self.marker, str) or not self.marker.strip():
            raise ValueError(f"scan {self.scan!r}: observation needs a marker name")
        if len(self.xyz) != 3:
            raise ValueError(f"{self.scan}/{self.marker}: xyz must have 3 values")
        xyz = tuple(float(v) for v in self.xyz)
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"{self.scan}/{self.marker}: non-finite coordinate {xyz}")
        object.__setattr__(self, "xyz", xyz)
        if self.sigma_mm is not None:
            if not (math.isfinite(self.sigma_mm) and self.sigma_mm > 0):
                raise ValueError(
                    f"{self.scan}/{self.marker}: sigma_mm must be a positive number"
                )
        where = f"{self.scan}/{self.marker}"
        if not isinstance(self.kind, str) or not _CLASS_RE.match(self.kind):
            raise ValueError(f"{where}: class must be a short lowercase name (got {self.kind!r})")
        if not isinstance(self.position, str) or not isinstance(self.source, str):
            raise ValueError(f"{where}: position and source must be strings")
        if self.position_key and self.kind != DEFAULT_CLASS:
            raise ValueError(f"{where}: only cones can belong to a position")
        if self.normal is not None:
            n = tuple(float(v) for v in self.normal)
            norm = math.sqrt(sum(v * v for v in n)) if len(n) == 3 else 0.0
            if not (math.isfinite(norm) and norm > 0):
                raise ValueError(f"{where}: normal must be a non-zero 3-vector")
            object.__setattr__(self, "normal", tuple(v / norm for v in n))
        if self.offset_mm is not None and not math.isfinite(self.offset_mm):
            raise ValueError(f"{where}: offset_mm must be finite")
        if self.fit_sigma_mm is not None and not (
            math.isfinite(self.fit_sigma_mm) and self.fit_sigma_mm >= 0
        ):
            raise ValueError(f"{where}: fit_sigma_mm must be >= 0")
        if self.face_xyz is not None:
            f = tuple(float(v) for v in self.face_xyz)
            if len(f) != 3 or not all(math.isfinite(v) for v in f):
                raise ValueError(f"{where}: face_xyz must be 3 finite values")
            object.__setattr__(self, "face_xyz", f)
        if self.offset_n is not None:
            if int(self.offset_n) != self.offset_n or self.offset_n < 0:
                raise ValueError(f"{where}: offset_n must be a count >= 0")
            object.__setattr__(self, "offset_n", int(self.offset_n))
        if self.offset_sigma_mm is not None and not (
            math.isfinite(self.offset_sigma_mm) and self.offset_sigma_mm >= 0
        ):
            raise ValueError(f"{where}: offset_sigma_mm must be >= 0")
        if self.xyz_detect is not None:
            x = tuple(float(v) for v in self.xyz_detect)
            if len(x) != 3 or not all(math.isfinite(v) for v in x):
                raise ValueError(f"{where}: xyz_detect must be 3 finite values")
            object.__setattr__(self, "xyz_detect", x)
        if (self.sigma_n_mm is None) != (self.sigma_t_mm is None):
            raise ValueError(f"{where}: give both sigma_n_mm and sigma_t_mm, or neither")
        if self.sigma_n_mm is not None:
            if self.normal is None:
                raise ValueError(f"{where}: sigma_n_mm / sigma_t_mm need a normal")
            for name in ("sigma_n_mm", "sigma_t_mm"):
                v = getattr(self, name)
                if not (math.isfinite(v) and v > 0):
                    raise ValueError(f"{where}: {name} must be a positive number")

    @property
    def position_key(self):
        return self.position_id or self.position

    def has_dot_point(self) -> bool:
        """A sticker whose xyz is its silver-dot point (version 3 fields present)."""
        return self.face_xyz is not None and self.normal is not None and self.offset_mm is not None

    def dot_point_error(self) -> str | None:
        """Why ``xyz`` is not ``face_xyz + offset_mm * normal``, or None (also
        without those fields). Writing refuses such a row; reading marks it unused."""
        if not self.has_dot_point():
            return None
        top = tuple(f + self.offset_mm * n for f, n in zip(self.face_xyz, self.normal))
        if max(abs(a - b) for a, b in zip(top, self.xyz)) <= 1e-6:
            return None
        return f"xyz is not face_xyz + offset_mm * normal ({tuple(round(v, 6) for v in top)})"


@dataclass
class MarkerSet:
    """All observations of a project, in file order."""

    observations: list[Observation] = field(default_factory=list)
    sigma_mm: float | None = None

    def __post_init__(self) -> None:
        if self.sigma_mm is not None and not (
            math.isfinite(self.sigma_mm) and self.sigma_mm > 0
        ):
            raise ValueError("sigma_mm must be a positive number")

    def __len__(self) -> int:
        return len(self.observations)

    def __iter__(self):
        return iter(self.observations)

    def used(self) -> list[Observation]:
        return [o for o in self.observations if o.use]

    def scans(self) -> list[str]:
        """Scan ids that appear, in first-seen order."""
        return list(dict.fromkeys(o.scan for o in self.observations))

    def markers(self) -> list[str]:
        """Marker names that appear, in first-seen order."""
        return list(dict.fromkeys(o.marker for o in self.observations))

    def classes(self) -> list[str]:
        """Marker classes that appear (``cone``, ``sticker``, …), first-seen order."""
        return list(dict.fromkeys(o.kind for o in self.observations))

    def sigma_of(self, obs: Observation) -> float | None:
        """Noise per coordinate for ``obs`` (its own, else the default, else None)."""
        return obs.sigma_mm if obs.sigma_mm is not None else self.sigma_mm


def markers_path(project_dir: str | Path) -> Path:
    """``<project>/registration/markers.json``."""
    return Path(project_dir) / MARKERS_DIR / MARKERS_FILE


def _obs_to_json(o: Observation) -> dict:
    d: dict = {"scan": o.scan, "marker": o.marker, "xyz": [float(v) for v in o.xyz]}
    if not o.use:
        d["use"] = False
    if o.sigma_mm is not None:
        d["sigma_mm"] = float(o.sigma_mm)
    if o.note:
        d["note"] = o.note
    if o.position_id:
        d["position_id"] = o.position_id
    elif o.position:
        d["position"] = o.position
    if o.source:
        d["source"] = o.source
    if o.kind != DEFAULT_CLASS:
        d["class"] = o.kind
    if o.normal is not None:
        d["normal"] = [float(v) for v in o.normal]
    if o.offset_mm is not None:
        d["offset_mm"] = float(o.offset_mm)
    if o.fit_sigma_mm is not None:
        d["fit_sigma_mm"] = float(o.fit_sigma_mm)
    if o.face_xyz is not None:
        d["face_xyz"] = [float(v) for v in o.face_xyz]
    if o.offset_n is not None:
        d["offset_n"] = int(o.offset_n)
    if o.offset_sigma_mm is not None:
        d["offset_sigma_mm"] = float(o.offset_sigma_mm)
    if o.xyz_detect is not None:
        d["xyz_detect"] = [float(v) for v in o.xyz_detect]
    if o.sigma_n_mm is not None and o.kind != "sticker":  # stickers: the settings (see _obs_from_json)
        d["sigma_n_mm"] = float(o.sigma_n_mm)
        d["sigma_t_mm"] = float(o.sigma_t_mm)
    return d


def _obs_from_json(d: dict, index: int) -> Observation:
    if not isinstance(d, dict):
        raise ValueError(f"observations[{index}] must be an object")
    for key in ("scan", "marker", "xyz"):
        if key not in d:
            raise ValueError(f"observations[{index}] is missing '{key}'")
    sigma = d.get("sigma_mm")
    normal = d.get("normal")
    offset = d.get("offset_mm")
    fit_sigma = d.get("fit_sigma_mm")
    face = d.get("face_xyz")
    n_dot = d.get("offset_n")
    h_sigma = d.get("offset_sigma_mm")
    sn, st = d.get("sigma_n_mm"), d.get("sigma_t_mm")
    xd = d.get("xyz_detect")
    if d.get("class") == "sticker":
        # Stickers come only from the export, whose noise is a setting of the
        # adjustment; values here were written by an older export (its then
        # settings) and would silently override the current ones.
        sn = st = None
    try:
        return Observation(
            scan=str(d["scan"]),
            marker=str(d["marker"]),
            xyz=tuple(d["xyz"]),
            use=d.get("use", True),
            sigma_mm=None if sigma is None else float(sigma),
            note=str(d.get("note", "")),
            kind=str(d.get("class", DEFAULT_CLASS)),
            normal=None if normal is None else tuple(normal),
            offset_mm=None if offset is None else float(offset),
            fit_sigma_mm=None if fit_sigma is None else float(fit_sigma),
            face_xyz=None if face is None else tuple(face),
            offset_n=None if n_dot is None else n_dot,
            offset_sigma_mm=None if h_sigma is None else float(h_sigma),
            sigma_n_mm=None if sn is None else float(sn),
            sigma_t_mm=None if st is None else float(st),
            xyz_detect=None if xd is None else tuple(xd),
            position=d.get("position", ""),
            position_id=d.get("position_id", ""),
            source=d.get("source", ""),
        )
    except (TypeError, ValueError) as e:
        raise ValueError(f"observations[{index}]: {e}") from e


def markers_doc(markers: MarkerSet) -> dict:
    """The JSON document ``markers.json`` holds for ``markers`` (ValueError for an observation it cannot hold)."""
    for o in markers.observations:
        err = o.dot_point_error()
        if err:
            raise ValueError(f"{o.scan}/{o.marker}: {err}")
    doc: dict = {"version": MARKERS_VERSION, "units": "mm"}
    if markers.sigma_mm is not None:
        doc["sigma_mm"] = float(markers.sigma_mm)
    doc["observations"] = [_obs_to_json(o) for o in markers.observations]
    return doc


def save_markers(project_dir: str | Path, markers: MarkerSet) -> Path:
    """Save changed observations atomically and retain the previous file."""
    path = markers_path(project_dir)
    document = markers_doc(markers)
    with project_writer(project_dir):
        if path.is_file():
            preserve_legacy_record(path, MARKERS)
            same = load_payload(path, MARKERS) == document
            if same and "format" in read_json(path):
                return path
            if not same:
                shutil.copy2(path, path.with_name(path.name + ".bak"))
        return store_payload(path, MARKERS, document, root=project_dir)


class ChangedMeanwhile(ValueError):
    """markers.json's hand-entered observations (the cones) are not the ones the state being saved was read from
    (another window saved meanwhile): nothing is written, so what that writer added is not dropped."""


def manual_digest(observations) -> str:
    """The digest of hand-entered (non-sticker) observations as markers.json holds them (order kept: the file's):
    the fingerprint a save compares with the file before writing (both windows use it)."""
    from cloudet.data.files import json_digest

    doc = markers_doc(MarkerSet(list(observations)))["observations"]
    return json_digest(doc)


def manual_digest_now(project_dir: str | Path) -> str:
    """:func:`manual_digest` of the hand-entered observations markers.json holds now."""
    ms = load_markers(project_dir)
    return manual_digest([o for o in ms.observations if o.kind != "sticker"] if ms is not None else [])


def load_markers(project_dir: str | Path) -> MarkerSet | None:
    """Read ``<project>/registration/markers.json``; ``None`` if absent.

    Earlier sticker coordinates are retained but unused until a new export
    supplies a silver-dot point. Reading never updates the file.
    """
    path = markers_path(project_dir)
    if not path.is_file():
        return None
    try:
        doc = load_payload(path, MARKERS)
    except UnsupportedRecord as error:
        raise UnsupportedRecord(f"{path}: unsupported markers version or format ({error})") from error
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: top level must be an object")
    version = int(doc.get("version", 1))
    if version > MARKERS_VERSION:
        raise ValueError(f"{path}: unsupported markers version {version}")
    units = doc.get("units", "mm")
    if units != "mm":
        raise ValueError(f"{path}: unsupported units {units!r} (only 'mm')")
    raw = doc.get("observations")
    if not isinstance(raw, list):
        raise ValueError(f"{path}: 'observations' must be a list")
    if version < MARKERS_VERSION and all(isinstance(row, dict) for row in raw):
        doc = migrate_markers_doc(doc)
        raw = doc["observations"]
    sigma = doc.get("sigma_mm")
    obs = [_sticker_without_dot_point_unused(_obs_from_json(d, i)) for i, d in enumerate(raw)]
    validate_position_links(project_dir, obs)
    return MarkerSet(obs, sigma_mm=None if sigma is None else float(sigma))


_UNUSED_STICKER_NOTE = "not used, export the stickers again"


def _sticker_without_dot_point_unused(o: Observation) -> Observation:
    """A sticker without its silver-dot fields (or whose fields disagree with
    its xyz) has no silver-dot point: whatever the file says, it is read as
    not used. It is kept until a sticker export replaces it; the note is added
    once (a sticker of an older version converted by ``cloudet migrate``
    carries it already)."""
    err = o.dot_point_error()
    if o.kind != "sticker" or (o.has_dot_point() and not err):
        return o
    if _UNUSED_STICKER_NOTE in o.note:  # noted when it was first read or converted
        return replace(o, use=False)
    why = f"sticker: {err}" if err else "sticker without its silver-dot point"
    note = f"{why}; {_UNUSED_STICKER_NOTE}"
    return replace(o, use=False, note=f"{note} ({o.note})" if o.note else note)


def migrate_markers_doc(doc: dict) -> dict | None:
    """``markers.json`` of version 1 or 2 as version 3 (None when it is current; ``cloudet migrate``).

    Those versions stored a sticker at the black print's height (or at the
    face): there is no silver-dot point to convert to, so each sticker is kept
    as not used, with a note, until a sticker export replaces it. Everything
    else (cones, other classes) is kept as it is.
    """
    if not isinstance(doc, dict):
        raise ValueError("markers.json: top level must be an object")
    version = int(doc.get("version", 1))
    if version >= MARKERS_VERSION:
        return None
    raw = doc.get("observations")
    if not isinstance(raw, list) or not all(isinstance(d, dict) for d in raw):
        raise ValueError("markers.json: 'observations' must be a list of objects (left as it is)")
    out = {**doc, "version": MARKERS_VERSION}
    obs = []
    for d in raw:
        if d.get("class") == "sticker" and _UNUSED_STICKER_NOTE not in str(d.get("note", "")):
            note = f"version {version} sticker: not at its silver dot; {_UNUSED_STICKER_NOTE}"
            old = str(d.get("note", ""))
            d = {**d, "use": False, "note": f"{note} ({old})" if old else note}
        elif d.get("class") == "sticker":
            d = {**d, "use": False}
        obs.append(d)
    out["observations"] = obs
    return out


# --- CSV / pasted text ------------------------------------------------------

_ALIASES = {
    "scan": ("scan", "scan_id", "position", "station"),
    "marker": ("marker", "marker_id", "target", "cone", "name"),
    "x": ("x", "x_mm"),
    "y": ("y", "y_mm"),
    "z": ("z", "z_mm"),
    "use": ("use", "enabled"),
    "sigma_mm": ("sigma_mm", "sigma"),
    "note": ("note", "comment"),
    "class": ("class", "kind", "type"),
}
_DEFAULT_ORDER = ("scan", "marker", "x", "y", "z")
# Columns of a row without a header, in this order (the first five required).
COLUMN_ORDER = (*_DEFAULT_ORDER, "use", "sigma_mm", "note", "class")


def _split_rows(text: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    first = lines[0]
    for cand in (",", "\t", ";"):
        if cand in first:
            return [
                [c.strip() for c in row]
                for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=cand)
            ]
    return [ln.split() for ln in lines]  # whitespace separated


def _parse_bool(s: str, where: str) -> bool:
    v = s.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"{where}: cannot read {s!r} as yes/no")


def parse_markers_text(text: str) -> list[Observation]:
    """Parse CSV / tab / semicolon / whitespace separated observations.

    Columns are ``scan, marker, x, y, z`` (optionally ``use``, ``sigma_mm``,
    ``note``, ``class``). A header row is one that names at least three known
    columns; with a header, columns are found by name (case-insensitive;
    common aliases such as ``target`` for ``marker`` work) and may be in any
    order. Without a header the columns are taken in :data:`COLUMN_ORDER`.
    No value is dropped silently: a value in a column the header does not
    name (or past the last column of :data:`COLUMN_ORDER`) is an error. Blank
    lines and ``#`` comments are skipped. Raises ``ValueError`` naming the
    bad row.
    """
    text = text.lstrip("﻿")
    rows = _split_rows(text)
    if not rows:
        raise ValueError("no data rows found")

    first = rows[0]
    known = {a for aliases in _ALIASES.values() for a in aliases}
    # A header row names its columns; a data row has numbers in x, y, z.
    has_header = sum(c.strip().lower() in known for c in first) >= 3
    if has_header:
        names = [c.strip().lower() for c in first]
        index: dict[str, int] = {}
        for key, aliases in _ALIASES.items():
            for i, name in enumerate(names):
                if name in aliases:
                    index[key] = i
                    break
        missing = [k for k in _DEFAULT_ORDER if k not in index]
        if missing:
            raise ValueError(
                f"header is missing column(s): {', '.join(missing)} "
                f"(found: {', '.join(first)})"
            )
        unknown = [c for i, c in enumerate(first) if c.strip() and i not in index.values()]
        if unknown:
            raise ValueError(
                f"header column(s) not understood: {', '.join(unknown)} "
                f"(known: {', '.join(COLUMN_ORDER)})"
            )
        body = rows[1:]
        first_line = 2
    else:
        index = {k: i for i, k in enumerate(COLUMN_ORDER)}
        body = rows
        first_line = 1

    out: list[Observation] = []
    for n, row in enumerate(body, start=first_line):
        where = f"row {n}"
        need = max(index[k] for k in _DEFAULT_ORDER) + 1
        if len(row) < need:
            raise ValueError(f"{where}: expected at least {need} columns, got {len(row)}")
        extra = [c for i, c in enumerate(row) if c.strip() and i not in index.values()]
        if extra:
            raise ValueError(
                f"{where}: value(s) {', '.join(map(repr, extra))} in no known column "
                + ("(columns are named by the header)" if has_header
                   else f"(without a header the columns are {', '.join(COLUMN_ORDER)})")
            )

        def cell(key: str) -> str | None:
            i = index.get(key)
            return row[i].strip() if i is not None and i < len(row) else None

        try:
            xyz = tuple(float(cell(k)) for k in ("x", "y", "z"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise ValueError(f"{where}: x, y, z must be numbers (got {row[index['x']:index['z'] + 1]})") from None
        use_s = cell("use")
        sigma_s = cell("sigma_mm")
        try:
            out.append(
                Observation(
                    scan=cell("scan") or "",
                    marker=cell("marker") or "",
                    xyz=xyz,  # type: ignore[arg-type]
                    use=True if not use_s else _parse_bool(use_s, where),
                    sigma_mm=float(sigma_s) if sigma_s else None,
                    note=cell("note") or "",
                    kind=(cell("class") or DEFAULT_CLASS).lower(),
                )
            )
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
    return out


def read_markers_csv(path: str | Path) -> list[Observation]:
    """Read observations from a CSV / TSV file (see :func:`parse_markers_text`)."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = Path(path).read_text(encoding="cp932")  # common for Japanese Excel
    try:
        return parse_markers_text(text)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None

STICKER_CLASS = "sticker"


def manual_observations(root: str | Path) -> list:
    """The hand-entered (non-sticker) observations of ``markers.json``."""
    ms = load_markers(root)
    return [] if ms is None else [o for o in ms.observations if o.kind != STICKER_CLASS]
