"""Reference points (cones): each point's observations per scan (in that scan's frame) and its world position
(optional), in ``objects/references.json``.

A world position is used as one of: ``none`` (estimated: the default, and how every cone is used now), ``fixed``,
``uncertain`` (with its covariance) or ``initial`` (a starting value only). A covariance (or σ) is either not in
the file (None) or given — and a given 0 is 0, not "unknown". Values typed or corrected by hand keep when and
the value before (``edits``).

:func:`import_table` reads a table: with a scan column, observations per scan (``cones_import.csv`` as it is);
without, world positions (ID, X, Y, Z, σ). Each row is checked before anything is taken: an ID twice, an unknown
scan, a value that is not a number, no σ, an ID tied to nothing.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.data.objects import now
from cloudet.data.record_validation import validate_position_links
from cloudet.data.formats import REFERENCES, load_payload, store_payload

__all__ = ["RefObservation", "RefPoint", "References", "RowCheck", "WORLD_USES", "World", "import_table",
           "load_references", "references_path", "save_references"]

REFERENCES_VERSION = 1
WORLD_USES = ("none", "fixed", "uncertain", "initial")


def references_path(root: str | Path) -> Path:
    return Path(root) / "objects" / "references.json"


def _cov(v) -> np.ndarray | None:
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (3, 3) or not np.all(np.isfinite(a)) or not np.allclose(a, a.T) or \
            np.linalg.eigvalsh(a).min() < -1e-12 * max(1.0, float(np.abs(a).max())):
        raise ValueError(f"a covariance is a symmetric 3 × 3 matrix, not negative (got {v!r})")
    return a


@dataclass
class World:
    xyz: tuple
    covariance: np.ndarray | None = None  # None: not in the file (≠ zeros: known exactly)
    use: str = "none"

    def __post_init__(self):
        if self.use not in WORLD_USES:
            raise ValueError(f"a world position is used as one of {WORLD_USES}, not {self.use!r}")
        self.xyz = tuple(float(x) for x in self.xyz)
        self.covariance = _cov(self.covariance)
        if self.use == "uncertain" and self.covariance is None:
            raise ValueError("a world position used with its uncertainty needs a covariance")


@dataclass
class RefObservation:
    scan: str
    xyz: tuple
    covariance: np.ndarray | None = None  # None: not in the file
    use: bool = True
    note: str = ""
    source: str = ""  # where it was read from (file:row, markers.json) or "typed" / "pasted" (by hand)
    kind: str = "cone"  # its class in markers.json (cone, …; never sticker)
    position: str = ""
    position_id: str = ""

    @property
    def position_key(self):
        return self.position_id or self.position

    def __post_init__(self):
        self.xyz = tuple(float(x) for x in self.xyz)
        self.covariance = _cov(self.covariance)


@dataclass
class RefPoint:
    name: str
    world: World | None = None
    observations: list = field(default_factory=list)


@dataclass
class References:
    points: list = field(default_factory=list)
    edits: list = field(default_factory=list)
    # the save's commit record against markers.json (cloudet.register.reference_points): the hand-entered
    # observations' digest markers.json had before the save and the one it is written with; None: not recorded
    sync: dict | None = None

    def point(self, name: str) -> RefPoint:
        hit = next((p for p in self.points if p.name == name), None)
        if hit is None:
            raise KeyError(f"no reference point {name!r}")
        return hit

    def _edit(self, op, target, before, after, at) -> None:
        self.edits.append({"at": at or now(), "op": op, "target": target, "before": before, "after": after})

    def set_world(self, name: str, xyz, *, covariance=None, use: str = "none", at: str | None = None) -> None:
        """Type or correct a point's world position (kept: when, and the value before)."""
        p = self.point(name)
        before = None if p.world is None else _world_json(p.world)
        p.world = World(xyz, covariance, use)
        self._edit("set world", name, before, _world_json(p.world), at)

    def set_observation(self, name: str, scan: str, xyz, *, covariance=None, use: bool = True, note: str = "",
                        kind: str = "cone", source: str = "typed", position: str = "", position_id: str = "", at: str | None = None) -> None:
        """Type or correct one scan's observation of a point, a new point made when the name is new (kept: when,
        and the value before)."""
        try:
            p = self.point(name)
        except KeyError:
            p = RefPoint(name)
            self.points.append(p)
        old = next((o for o in p.observations if o.scan == scan), None)
        new = RefObservation(scan, xyz, covariance, use, note, source, kind, position, position_id)
        if old is None:
            p.observations.append(new)
        else:
            p.observations[p.observations.index(old)] = new
        self._edit("set observation", f"{name}@{scan}", None if old is None else _obs_json(old), _obs_json(new), at)

    def remove_observation(self, name: str, scan: str, *, at: str | None = None) -> None:
        """Remove one scan's observation of a point (kept: when, and the value before); a point left with neither
        observations nor a world position goes too."""
        p = self.point(name)
        old = next((o for o in p.observations if o.scan == scan), None)
        if old is None:
            raise KeyError(f"no observation of {name!r} in {scan!r}")
        p.observations.remove(old)
        if not p.observations and p.world is None:
            self.points.remove(p)
        self._edit("remove observation", f"{name}@{scan}", _obs_json(old), None, at)


def _world_json(w: World) -> dict:
    d = {"xyz": list(w.xyz), "use": w.use}
    if w.covariance is not None:
        d["covariance"] = w.covariance.tolist()
    return d


def _obs_json(o: RefObservation) -> dict:
    d = {"scan": o.scan, "xyz": list(o.xyz)}
    if o.covariance is not None:
        d["covariance"] = o.covariance.tolist()
    if not o.use:
        d["use"] = False
    if o.note:
        d["note"] = o.note
    if o.source:
        d["source"] = o.source
    if o.kind != "cone":
        d["kind"] = o.kind
    if o.position_id:
        d["position_id"] = o.position_id
    elif o.position:
        d["position"] = o.position
    return d


def to_json(refs: References) -> dict:
    return {"version": REFERENCES_VERSION, "units": "mm",
            "points": [{"name": p.name, **({"world": _world_json(p.world)} if p.world is not None else {}),
                        "observations": [_obs_json(o) for o in p.observations]} for p in refs.points],
            "edits": [dict(e) for e in refs.edits], **({"sync": dict(refs.sync)} if refs.sync else {})}


def from_json(doc: dict) -> References:
    if int(doc.get("version", 1)) > REFERENCES_VERSION:
        raise ValueError(f"references.json version {doc.get('version')} is newer than this cloudet reads")
    pts = []
    for d in doc.get("points") or ():
        w = d.get("world")
        pts.append(RefPoint(str(d["name"]),
                            None if w is None else World(w["xyz"], w.get("covariance"), w.get("use", "none")),
                            [RefObservation(str(o["scan"]), o["xyz"], o.get("covariance"), o.get("use", True),
                                            str(o.get("note", "")), str(o.get("source", "")),
                                            str(o.get("kind", "cone")), str(o.get("position", "")),
                                            str(o.get("position_id", "")))
                             for o in d.get("observations") or ()]))
    return References(pts, [dict(e) for e in doc.get("edits") or ()], dict(doc["sync"]) if doc.get("sync") else None)


def save_references(root: str | Path, refs: References) -> Path:
    return store_payload(references_path(root), REFERENCES, to_json(refs), root=root)


def load_references(root: str | Path) -> References | None:
    path = references_path(root)
    try:
        references = from_json(load_payload(path, REFERENCES))
    except FileNotFoundError:
        return None
    validate_position_links(root, (observation for point in references.points for observation in point.observations))
    return references


# ---------------------------------------------------------------------- tables


@dataclass(frozen=True)
class RowCheck:
    row: int  # 1-based, the header is row 1
    level: str  # "error" (the row is not taken) | "notice" | "info" (said, not counted as a notice)
    text: str


_HEAD = {"name": ("id", "name", "marker", "point", "label", "point_label"), "scan": ("scan", "scan_id"),
         "x": ("x",), "y": ("y",), "z": ("z",), "sigma": ("sigma", "sigma_mm", "s", "σ"),
         "use": ("use",), "class": ("class", "kind"), "note": ("note", "comment"),
         "sx": ("sx", "sigma_x"), "sy": ("sy", "sigma_y"), "sz": ("sz", "sigma_z")}


def _norm(h: str) -> str:
    h = h.strip().lower().replace(" ", "_").replace("-", "_")
    return h.split("[")[0].split("(")[0].strip("_")


def reference_columns(header: list[str]) -> dict[str, int | None]:
    """Map reference point fields to column indices in a table header."""
    normalized = [_norm(label) for label in header]
    return {key: next((index for index, label in enumerate(normalized) if label in names), None)
            for key, names in _HEAD.items()}


def _num(s: str) -> float:
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(s)
    return v


def import_table(text_or_path, *, scans=(), known_ids=None, source: str = "",
                 default_sigma_mm: float | None = None) -> tuple[References, list[RowCheck]]:
    """A table as reference points, and the checks of its rows (rows with an error are not taken). With a scan
    column: observations per scan; without: world positions (used as ``none`` until a person chooses). σ (or
    sx, sy, sz) gives a diagonal covariance; without it the covariance is not in the file (None).
    ``scans``: the project's scans (an unknown one is an error); ``known_ids``: names something else carries
    (markers, Mark's points) — an ID among none of them is said.

    ``default_sigma_mm`` (the σ an observation without its own takes: markers.json's ``sigma_mm``): given, an
    observation per scan without σ is told as ``info`` ("σ: file default …", not a notice: it is how the file is
    meant to be read), and one with σ different per axis (sx, sy, sz, or "a / b / c") is an error on that row
    (markers.json holds one σ per observation). Not given: both as before (a notice "no σ"; per axis kept)."""
    if isinstance(text_or_path, Path) or (isinstance(text_or_path, str) and "\n" not in text_or_path
                                           and Path(text_or_path).is_file()):
        p = Path(text_or_path)
        text, source = p.read_text(encoding="utf-8-sig"), source or p.name
    else:
        text = str(text_or_path)
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return References(), [RowCheck(1, "error", "the table is empty")]
    col = reference_columns(rows[0])
    checks = []
    for need in ("name", "x", "y", "z"):
        if col[need] is None:
            return References(), [RowCheck(1, "error", f"no {need} column (header: {', '.join(rows[0])})")]
    per_scan = col["scan"] is not None
    scans = set(scans)
    refs, seen = References(), set()

    def cell(r, k):
        i = col[k]
        return r[i].strip() if i is not None and i < len(r) else ""

    for i, r in enumerate(rows[1:], start=2):
        name = cell(r, "name")
        if not name:
            checks.append(RowCheck(i, "error", "no ID"))
            continue
        try:
            xyz = tuple(_num(cell(r, k)) for k in ("x", "y", "z"))
        except ValueError:
            checks.append(RowCheck(i, "error", f"{name}: a coordinate is not a number"))
            continue
        cov = None
        try:
            if default_sigma_mm is not None and "/" in cell(r, "sigma"):  # per axis, as the table writes one ("a / b / c")
                parts = [t.strip() for t in cell(r, "sigma").split("/")]
                if len(parts) != 3:
                    raise ValueError(cell(r, "sigma"))
                sig = [_num(t) for t in parts]
            elif cell(r, "sigma"):
                sig = [_num(cell(r, "sigma"))] * 3
            elif any(cell(r, k) for k in ("sx", "sy", "sz")):
                if not all(cell(r, k) for k in ("sx", "sy", "sz")):
                    checks.append(RowCheck(i, "error", f"{name}: σ given for some axes only"))
                    continue
                sig = [_num(cell(r, k)) for k in ("sx", "sy", "sz")]
            else:
                sig = None
            if sig is not None:
                if min(sig) < 0:
                    raise ValueError("negative")
                cov = np.diag(np.square(sig))
        except ValueError:
            checks.append(RowCheck(i, "error", f"{name}: σ is not a number of 0 or more"))
            continue
        scan = cell(r, "scan") if per_scan else None
        if per_scan and default_sigma_mm is not None and cov is not None and len(set(np.diag(cov))) > 1:
            checks.append(RowCheck(i, "error", f"{name}: σ differs per axis ({' / '.join(f'{v:g}' for v in np.sqrt(np.diag(cov)))}); "
                                               "markers.json holds one σ per observation: give one σ"))
            continue
        if per_scan and not scan:
            checks.append(RowCheck(i, "error", f"{name}: no scan"))
            continue
        use_text = cell(r, "use").lower()
        if use_text not in ("", "true", "1", "yes", "false", "0", "no"):
            checks.append(RowCheck(i, "error", f"{name}: use is {cell(r, 'use')!r} (true or false)"))
            continue
        key = (scan, name)
        if key in seen:
            checks.append(RowCheck(i, "error", f"{name}" + (f" in {scan}" if scan else "") + " twice; the first is kept"))
            continue
        if per_scan and scans and scan not in scans:
            checks.append(RowCheck(i, "error", f"{name}: unknown scan {scan!r}"))
            continue
        seen.add(key)
        if cov is None and per_scan and default_sigma_mm is not None:
            checks.append(RowCheck(i, "info", f"{name}: σ: file default {default_sigma_mm:g} mm"))
        elif cov is None:
            checks.append(RowCheck(i, "notice", f"{name}: no σ (its covariance is not in the file)"))
        if known_ids is not None and name not in known_ids:
            checks.append(RowCheck(i, "notice", f"{name}: tied to no marker or Mark point"))
        try:
            p = refs.point(name)
        except KeyError:
            p = RefPoint(name)
            refs.points.append(p)
        if per_scan:
            use = use_text not in ("false", "0", "no")
            p.observations.append(RefObservation(scan, xyz, cov, use, cell(r, "note"), f"{source}:{i}",
                                                 cell(r, "class").lower() or "cone"))
        else:
            p.world = World(xyz, cov, "none")
    return refs, checks
