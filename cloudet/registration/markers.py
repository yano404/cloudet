"""``registration/markers.json``: marker (cone / target) observations.

One *observation* is "scan S measured marker M at xyz". Markers measured by
several scans are what ties those scans together. The marker's own position is
not stored: it is an unknown that registration estimates.

Layout::

    <project>/
      registration/
        markers.json

Format (version 1)::

    {
      "version": 1,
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
* ``normal`` (unit vector) and ``offset_mm`` (sticker height along it):
  optional, for stickers. A sticker's ``xyz`` is the centre of its top
  (printed) surface, the point photogrammetry measures; ``xyz - offset_mm *
  normal`` is the face it is stuck on. (Version 1 files held the face point;
  they are moved to the surface on reading. A version 1 sticker without
  ``offset_mm`` / ``normal`` has no surface point: it is read with
  ``use = false`` and a note, until a sticker export replaces it.)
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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from cloudet.registration._jsonio import read_json, write_json_atomic

__all__ = [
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
MARKERS_VERSION = 2  # 2: a sticker's xyz is its top-surface centre (1: the face under it)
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
    if o.kind != DEFAULT_CLASS:
        d["class"] = o.kind
    if o.normal is not None:
        d["normal"] = [float(v) for v in o.normal]
    if o.offset_mm is not None:
        d["offset_mm"] = float(o.offset_mm)
    if o.fit_sigma_mm is not None:
        d["fit_sigma_mm"] = float(o.fit_sigma_mm)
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
    try:
        return Observation(
            scan=str(d["scan"]),
            marker=str(d["marker"]),
            xyz=tuple(d["xyz"]),
            use=bool(d.get("use", True)),
            sigma_mm=None if sigma is None else float(sigma),
            note=str(d.get("note", "")),
            kind=str(d.get("class", DEFAULT_CLASS)),
            normal=None if normal is None else tuple(normal),
            offset_mm=None if offset is None else float(offset),
            fit_sigma_mm=None if fit_sigma is None else float(fit_sigma),
        )
    except (TypeError, ValueError) as e:
        raise ValueError(f"observations[{index}]: {e}") from e


def save_markers(project_dir: str | Path, markers: MarkerSet) -> Path:
    """Write ``<project>/registration/markers.json`` (atomic); return its path."""
    doc: dict = {"version": MARKERS_VERSION, "units": "mm"}
    if markers.sigma_mm is not None:
        doc["sigma_mm"] = float(markers.sigma_mm)
    doc["observations"] = [_obs_to_json(o) for o in markers.observations]
    return write_json_atomic(markers_path(project_dir), doc)


def load_markers(project_dir: str | Path) -> MarkerSet | None:
    """Read ``<project>/registration/markers.json``; ``None`` if absent.

    Raises ``ValueError`` for a malformed file or an unsupported version.
    """
    path = markers_path(project_dir)
    if not path.is_file():
        return None
    doc = read_json(path)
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
    sigma = doc.get("sigma_mm")
    obs = [_obs_from_json(d, i) for i, d in enumerate(raw)]
    if version < 2:
        obs = [_v1_sticker_to_surface(o) for o in obs]
    obs = [_heightless_sticker_unused(o) for o in obs]
    return MarkerSet(obs, sigma_mm=None if sigma is None else float(sigma))


HEIGHTLESS_NOTE = "sticker without height: not used; export the stickers again"


def _v1_sticker_to_surface(o: Observation) -> Observation:
    """Version 1 stored a sticker at the face under it; version 2 at its top surface."""
    if o.kind != "sticker" or o.offset_mm is None or o.normal is None:
        return o  # no surface point: _heightless_sticker_unused
    xyz = tuple(float(x + o.offset_mm * n) for x, n in zip(o.xyz, o.normal))
    return replace(o, xyz=xyz)


def _heightless_sticker_unused(o: Observation) -> Observation:
    """A sticker without height has no surface point (its xyz is on the face):
    whatever the file says, it is read as not used. It is kept until a sticker
    export replaces it."""
    if o.kind != "sticker" or (o.offset_mm is not None and o.normal is not None):
        return o
    note = o.note if o.note.startswith(HEIGHTLESS_NOTE) else (
        f"{HEIGHTLESS_NOTE} ({o.note})" if o.note else HEIGHTLESS_NOTE)
    return replace(o, use=False, note=note)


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
