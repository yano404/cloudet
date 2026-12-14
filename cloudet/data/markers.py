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

from dataclasses import replace
from pathlib import Path

from cloudet.data.files import project_writer, read_json
from cloudet.data.record_validation import validate_position_links
from cloudet.data.records import UnsupportedRecord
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


from cloudet.data.marker_text import (
    COLUMN_ORDER,
    parse_markers_text,
    read_markers_csv,
)
from cloudet.data.marker_types import DEFAULT_CLASS, STICKER_CLASS, MarkerSet, Observation

MARKERS_DIR = "registration"
MARKERS_FILE = "markers.json"
MARKERS_VERSION = 3  # 3: a sticker's xyz is the top of its silver dot (2: of its black print; 1: the face)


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
    if o.plane_id is not None:
        d["plane_id"] = o.plane_id
    if o.circle_index is not None:
        d["circle_index"] = o.circle_index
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
            plane_id=d.get("plane_id"),
            circle_index=d.get("circle_index"),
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
    if markers.retired_stickers:
        doc["retired_stickers"] = [_obs_to_json(row) for row in markers.retired_stickers]
    return doc


def _retired_stickers(previous, current):
    """Reserve names removed by a save, keeping their published measurements."""
    active = {row["marker"] for row in current["observations"] if row.get("class") == STICKER_CLASS}
    removed = [row for row in previous.get("observations", ())
               if row.get("class") == STICKER_CLASS and row["marker"] not in active]
    retired = {}
    for row in (*previous.get("retired_stickers", ()), *current.get("retired_stickers", ()), *removed):
        identity = (row["marker"], row["scan"], row.get("plane_id"), row.get("circle_index"), tuple(row["xyz"]))
        retired.setdefault(identity, row)
    return list(retired.values())


def save_markers(project_dir: str | Path, markers: MarkerSet) -> Path:
    """Save changed observations atomically and retain the previous file."""
    path = markers_path(project_dir)
    document = markers_doc(markers)
    with project_writer(project_dir):
        previous = load_payload(path, MARKERS) if path.is_file() else {}
        if retired := _retired_stickers(previous, document):
            document["retired_stickers"] = retired
        same = previous == document
        if same and "format" in read_json(path):
            return path
        return store_payload(path, MARKERS, document, root=project_dir, backup_previous=not same)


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


def load_markers(project_dir: str | Path, *, scans=None) -> MarkerSet | None:
    """Read ``<project>/registration/markers.json``; ``None`` if absent.

    Earlier sticker coordinates are retained but unused until a new export
    supplies a silver-dot point. Reading never updates the file.
    """
    path = markers_path(project_dir)
    try:
        doc = load_payload(path, MARKERS)
    except FileNotFoundError:
        return None
    except UnsupportedRecord as error:
        raise UnsupportedRecord(f"{path}: unsupported markers version or format ({error})") from error
    markers = markers_from_payload(path, doc)
    validate_position_links(project_dir, markers, scans=scans)
    return markers


def markers_from_payload(path: Path, doc: dict) -> MarkerSet:
    """Read observations from already decoded record values."""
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
    retired = doc.get("retired_stickers", [])
    if not isinstance(retired, list):
        raise ValueError(f"{path}: 'retired_stickers' must be a list")
    return MarkerSet(obs, sigma_mm=None if sigma is None else float(sigma),
                     retired_stickers=tuple(_obs_from_json(row, index) for index, row in enumerate(retired)))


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
