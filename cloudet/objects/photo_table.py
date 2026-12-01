"""The photogrammetry points as a table to read, type and correct (layout design R1a / R1b's Photogrammetry tab): one
row per point (name · X · Y · Z · σX · σY · σZ · use · note), checked row by row, saved to
``registration/photogrammetry.json`` (the file ``cloudet photogrammetry import`` writes; the adjustment reads).

* :func:`read_points_text`: a file read as ``cloudet photogrammetry import`` reads it (its format and its names
  twice refuse the whole file, as there); :func:`import_notes`: what is said of the points read (their count and σ,
  two names for one point, names not in the naming rule).
* :func:`point_rows` / :func:`check_rows` / :func:`apply_rows`: the table's rows, their checks, and the points they
  make. A row not changed keeps its point as it is (its covariance too); one typed or changed is recorded in the
  file's ``edits`` (when, the value before), as the reference points' and the objects' are.
* :func:`save_point_table`: written only over the file the table was read from (:func:`file_digest`): one saved
  meanwhile (another window, the CLI) is not overwritten.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.objects.model import now
from cloudet.registration._jsonio import read_json
from cloudet.registration.photogrammetry import (
    PhotoPoint,
    PhotoSet,
    describe_photogrammetry,
    parse_photogrammetry_text,
    photogrammetry_path,
    photogrammetry_warnings,
    save_photogrammetry,
)

__all__ = ["COLUMNS", "PointCheck", "TableChangedMeanwhile", "apply_rows", "check_rows", "file_digest",
           "import_notes", "load_point_edits", "name_notes", "point_rows", "read_points_text", "save_point_table"]

COLUMNS = ("name", "x", "y", "z", "sx", "sy", "sz", "use", "note")


@dataclass(frozen=True)
class PointCheck:
    row: int  # the row's index in the table
    level: str  # "error" (not saved until fixed) | "notice" | "info" (said, not counted)
    text: str


class TableChangedMeanwhile(ValueError):
    """photogrammetry.json is not the file the table was read from."""


def file_digest(root: str | Path) -> str:
    """The SHA-256 of photogrammetry.json as it is now ("" without one)."""
    p = photogrammetry_path(root)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def load_point_edits(root: str | Path) -> list:
    """The hand edits photogrammetry.json keeps (``edits``; none in a file the CLI wrote)."""
    p = photogrammetry_path(root)
    if not p.is_file():
        return []
    doc = read_json(p)
    return list(doc.get("edits") or []) if isinstance(doc, dict) else []


def read_points_text(text: str, *, units: str = "mm") -> list[PhotoPoint]:
    """The points of a file as ``cloudet photogrammetry import`` reads it (ValueError: its format, or a name
    twice — the whole file is refused, as there)."""
    points = parse_photogrammetry_text(text, units=units)
    PhotoSet(points)  # a name twice: refused
    return points


def name_notes(names) -> list[str]:
    """The names that do not follow the naming rule (Z + symbol + face + numbers), or whose symbol is not in the
    table: said, nothing refused (the objects are made from the names: such a point goes to no object)."""
    from cloudet.objects.names import parse_photo_name

    out = []
    for n in names:
        p = parse_photo_name(n)
        if p is None:
            out.append(f"{n}: not in the naming rule (Z + symbol + face + numbers)")
        elif not p.known:
            out.append(f"{n}: symbol {p.written!r} is not in the naming table (kept as written)")
    return out


def import_notes(points: list[PhotoPoint], *, units: str, default_sigma_mm: float | None) -> list[str]:
    """What is said of the points read: :func:`describe_photogrammetry` (count, σ, two names for one point) and
    the names not in the naming rule."""
    return describe_photogrammetry(points, units=units, default_sigma_mm=default_sigma_mm) + [
        f"note: {t}" for t in name_notes(p.name for p in points)]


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


def _unchanged(r: dict) -> PhotoPoint | None:
    """The row's point when the row still reads as it did (then kept as it is)."""
    p = r.get("point")
    if p is None:
        return None
    sx, sy, sz = _sigmas(p)
    same = (r.get("name", "").strip() == p.name and [r.get(k, "").strip() for k in ("sx", "sy", "sz")] == [sx, sy, sz]
            and r.get("note", "") == p.note and _use(r.get("use", "")) == p.use)
    if not same:
        return None
    try:
        xyz = [float(r[k]) for k in ("x", "y", "z")]
    except (KeyError, ValueError):
        return None
    return p if xyz == list(p.xyz) else None


def _use(text: str) -> bool:
    return str(text).strip().lower() not in ("false", "0", "no", "n", "f", "off")


def _point_of(r: dict) -> PhotoPoint:
    """A row as a point (ValueError: why not)."""
    name = r.get("name", "").strip()
    if not name:
        raise ValueError("no name")
    try:
        xyz = tuple(float(r.get(k, "")) for k in ("x", "y", "z"))
    except ValueError:
        raise ValueError(f"{name}: a coordinate is not a number") from None
    if not all(math.isfinite(v) for v in xyz):
        raise ValueError(f"{name}: a coordinate is not a number")
    texts = [r.get(k, "").strip() for k in ("sx", "sy", "sz")]
    sigma, cov = None, None
    if any(texts):
        if not all(texts):
            raise ValueError(f"{name}: σ given for some axes only")
        try:
            s = [float(t) for t in texts]
        except ValueError:
            raise ValueError(f"{name}: σ is not a number") from None
        if min(s) <= 0 or not all(math.isfinite(v) for v in s):
            raise ValueError(f"{name}: σ must be more than 0")
        old = r.get("point")
        if old is not None and old.covariance is not None and texts == _sigmas(old):
            cov = old.covariance  # σ not changed: its covariance as it was (correlations too)
        elif len(set(s)) == 1:
            sigma = s[0]
        else:
            cov = tuple(tuple(s[i] ** 2 if i == j else 0.0 for j in range(3)) for i in range(3))
    use_text = str(r.get("use", "")).strip().lower()
    if use_text not in ("", "true", "1", "yes", "y", "t", "on", "false", "0", "no", "n", "f", "off"):
        raise ValueError(f"{name}: use is {r.get('use')!r} (true or false)")
    return PhotoPoint(name, xyz, use=_use(use_text), sigma_mm=sigma, covariance=cov, note=r.get("note", ""))


def check_rows(rows: list[dict], *, default_sigma_mm: float | None = None,
               file_sigma_mm: float | None = None) -> tuple[list[PhotoPoint | None], list[PointCheck]]:
    """Each row's point (None for a row with an error) and every row's checks: no name, a name twice, a value that
    is not a number, σ for some axes only or not > 0 (errors); a name not in the naming rule, two names for one
    point (notices); no σ: the file's or the setting's default (said, not a notice)."""
    out: list[PhotoPoint | None] = []
    checks: list[PointCheck] = []
    seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        try:
            p = _unchanged(r) or _point_of(r)
        except ValueError as e:
            checks.append(PointCheck(i, "error", str(e)))
            out.append(None)
            continue
        if p.name in seen:
            checks.append(PointCheck(i, "error", f"{p.name}: the name is in row {seen[p.name] + 1} too"))
            out.append(None)
            continue
        seen[p.name] = i
        out.append(p)
        if p.sigma_mm is None and p.covariance is None:
            d, where = (file_sigma_mm, "file") if file_sigma_mm is not None else (default_sigma_mm, "setting")
            checks.append(PointCheck(i, "info", f"σ: default {d:g} mm ({where})" if d is not None else "σ: no default"))
    row_of = {p.name: i for i, p in enumerate(out) if p is not None}
    for text in name_notes(row_of):
        checks.append(PointCheck(row_of[text.split(":")[0]], "notice", text))
    good = [p for p in out if p is not None]
    for w in photogrammetry_warnings(good):
        checks.append(PointCheck(row_of[w.split(" and ")[0]], "notice", w))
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


def apply_rows(base: PhotoSet | None, rows: list[dict], points: list[PhotoPoint | None], *,
               at: str | None = None, why: str = "typed") -> tuple[PhotoSet, list[dict]]:
    """The points the checked rows make (:func:`check_rows`; ValueError when a row has an error), in the rows'
    order, the file's default σ kept; and the edits: each point added, changed or removed (when, the value
    before, ``why``: typed / pasted / read from a file)."""
    if any(p is None for p in points):
        raise ValueError("rows with an error cannot be saved: fix them first")
    at = at or now()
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


def save_point_table(root: str | Path, points: PhotoSet, edits: list[dict], *, based_on: str) -> Path:
    """Write photogrammetry.json with the edits added to those it keeps, only over the file the table was read
    from (``based_on``: :func:`file_digest` then): another writer's file is not overwritten
    (:class:`TableChangedMeanwhile`, nothing written)."""
    if file_digest(root) != based_on:
        raise TableChangedMeanwhile("registration/photogrammetry.json changed since the table was read (saved from "
                                    "another window or the CLI?): nothing was written; read it again")
    return save_photogrammetry(root, points, edits=load_point_edits(root) + list(edits))
