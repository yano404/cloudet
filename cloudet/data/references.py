"""Reference points (cones): each point's observations per scan (in that scan's frame) and its world position
(optional), in ``objects/references.json``.

A world position is used as one of: ``none`` (estimated: the default, and how every cone is used now), ``fixed``,
``uncertain`` (with its covariance) or ``initial`` (a starting value only). A covariance (or σ) is either not in
the file (None) or given — and a given 0 is 0, not "unknown". Values typed or corrected by hand keep when and
the value before (``edits``).

"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cloudet.data.files import project_writer, read_bytes, write_atomic
from cloudet.data.formats import REFERENCES, load_payload, store_payload
from cloudet.data.markers import load_markers, manual_digest
from cloudet.data.record_backups import backup_contents
from cloudet.data.records import edit_entry, record_backup_paths
from cloudet.data.scans import require_known_positions

__all__ = ["RefObservation", "RefPoint", "References", "WORLD_USES", "World",
           "load_references", "references_path", "save_references"]

REFERENCES_VERSION = 1
WORLD_USES = ("none", "fixed", "uncertain", "initial")


def references_path(root: str | Path) -> Path:
    return Path(root) / "objects" / "references.json"


def interrupted_reference_path(root: str | Path) -> Path:
    """Locate the original of an interrupted reference-point save."""
    path = references_path(root)
    return path.with_name(path.name + ".interrupted")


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
    reading_id: str = field(default="", compare=False)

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
    read_notice: str = field(default="", compare=False, repr=False)

    def point(self, name: str) -> RefPoint:
        hit = next((p for p in self.points if p.name == name), None)
        if hit is None:
            raise KeyError(f"no reference point {name!r}")
        return hit

    def set_world(self, name: str, xyz, *, covariance=None, use: str = "none", at: str | None = None) -> None:
        """Type or correct a point's world position (kept: when, and the value before)."""
        p = self.point(name)
        before = None if p.world is None else world_payload(p.world)
        p.world = World(xyz, covariance, use)
        self.edits.append(edit_entry("set world", name, before, world_payload(p.world), at))

    def set_observation(self, name: str, scan: str, xyz, *, covariance=None, use: bool = True, note: str = "",
                        kind: str = "cone", source: str = "typed", position: str = "", position_id: str = "", at: str | None = None) -> None:
        """Type or correct one scan's observation of a point, a new point made when the name is new (kept: when,
        and the value before)."""
        try:
            point = self.point(name)
        except KeyError:
            point = RefPoint(name)
            self.points.append(point)
        old = next((o for o in point.observations if o.scan == scan), None)
        new = RefObservation(scan, xyz, covariance, use, note, source, kind, position, position_id,
                             "" if old is None else old.reading_id)
        if old is None:
            point.observations.append(new)
        else:
            point.observations[point.observations.index(old)] = new
        self.edits.append(edit_entry("set observation", f"{name}@{scan}", None if old is None else reference_reading_payload(old), reference_reading_payload(new), at))

    def change_reading(self, name, scan, reading_id, *, use=None, note=None):
        """Change one probe reading's selection or note, without replacing its values."""
        point = self.point(name)
        matches = [(index, row) for index, row in enumerate(point.observations)
                   if row.scan == scan and (not reading_id or row.reading_id == reading_id)]
        if len(matches) != 1:
            raise ValueError(f"Choose a single current reading of {name} in {scan}.")
        index, before = matches[0]
        after = replace(before, use=before.use if use is None else use, note=before.note if note is None else note)
        if before.use != after.use or before.note != after.note:
            point.observations[index] = after
            self.edits.append(edit_entry("change reading", after.reading_id, reference_reading_payload(before), reference_reading_payload(after)))
        return after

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
        self.edits.append(edit_entry("remove observation", f"{name}@{scan}", reference_reading_payload(old), None, at))


def world_payload(world: World) -> dict:
    """Encode one world position and its uncertainty."""
    values = {"xyz": list(world.xyz), "use": world.use}
    if world.covariance is not None:
        values["covariance"] = world.covariance.tolist()
    return values


def reference_reading_payload(o: RefObservation) -> dict:
    """Encode one reading without discarding its identity or source."""
    payload = {"scan": o.scan, "xyz": list(o.xyz)}
    if o.covariance is not None:
        payload["covariance"] = o.covariance.tolist()
    if not o.use:
        payload["use"] = False
    if o.note:
        payload["note"] = o.note
    if o.reading_id:
        payload["reading_id"] = o.reading_id
    if o.source:
        payload["source"] = o.source
    if o.kind != "cone":
        payload["kind"] = o.kind
    if o.position_id:
        payload["position_id"] = o.position_id
    elif o.position:
        payload["position"] = o.position
    return payload


def reference_points_payload(refs: References) -> dict:
    return {"version": REFERENCES_VERSION, "units": "mm",
            "points": [{"name": p.name, **({"world": world_payload(p.world)} if p.world is not None else {}),
                        "observations": [reference_reading_payload(o) for o in p.observations]} for p in refs.points],
            "edits": [dict(e) for e in refs.edits]}


def reference_reading_from_payload(values: dict) -> RefObservation:
    """Read one probe measurement, including its identity and position."""
    return RefObservation(str(values["scan"]), values["xyz"], values.get("covariance"), values.get("use", True),
                          str(values.get("note", "")), str(values.get("source", "")), str(values.get("kind", "cone")),
                          str(values.get("position", "")), str(values.get("position_id", "")), values.get("reading_id", ""))


def world_from_payload(values: dict) -> World:
    """Read one world position and its uncertainty."""
    return World(values["xyz"], values.get("covariance"), values.get("use", "none"))


def references_from_payload(doc: dict) -> References:
    if int(doc.get("version", 1)) > REFERENCES_VERSION:
        raise ValueError(f"references.json version {doc.get('version')} is newer than this cloudet reads")
    points = []
    for point in doc.get("points") or ():
        world = point.get("world")
        readings = [reference_reading_from_payload(row) for row in point.get("observations") or ()]
        points.append(RefPoint(str(point["name"]), None if world is None else world_from_payload(world), readings))
    return References(points, [dict(edit) for edit in doc.get("edits") or ()])


def prior_reference_version(document, read_markers):
    """Identify the earlier cone observations if saving stopped before publication."""
    sync = document.get("sync") or {}
    if not sync or sync.get("before") == sync.get("after"):
        return None
    markers = read_markers()
    version = manual_digest([row for row in markers or () if row.kind != "sticker"])
    return version if version == sync.get("before") else None


def _prior_observation_version(root, document):
    return prior_reference_version(document, lambda: load_markers(root))


def _before_interrupted_save(path: Path, version: str) -> References:
    for backup in record_backup_paths(path):
        try:
            document = load_payload(backup, REFERENCES, contents=backup_contents(backup, REFERENCES))
        except (OSError, ValueError):
            continue
        if (document.get("sync") or {}).get("after") == version:
            references = references_from_payload(document)
            references.read_notice = "An interrupted save was left out. Showing the preceding reference points."
            return references
    return References(read_notice=(
        "An interrupted save was left out. Showing the preceding cone observations. "
        "The former reference details were not recorded separately."
    ))


def _keep_interrupted_record(root, path):
    try:
        previous = read_bytes(path)
    except FileNotFoundError:
        return
    if _prior_observation_version(root, load_payload(path, REFERENCES, contents=previous)) is None:
        return
    copy = interrupted_reference_path(root)
    if copy.is_file():
        if read_bytes(copy) != previous:
            raise ValueError("A different interrupted reference record is already kept.")
    else:
        write_atomic(copy, lambda output: output.write(previous), sync=True)


def save_references(root: str | Path, refs: References) -> Path:
    """Save the reference details, retaining the original of an interrupted save."""
    path = references_path(root)
    with project_writer(root):
        _keep_interrupted_record(root, path)
        return store_payload(path, REFERENCES, reference_points_payload(refs), root=root)


def load_references(root: str | Path, *, scans=None) -> References | None:
    """Read committed reference details without rewriting the on-disk record."""
    path = references_path(root)
    try:
        document = load_payload(path, REFERENCES)
    except FileNotFoundError:
        return None
    prior = _prior_observation_version(root, document)
    references = references_from_payload(document) if prior is None else _before_interrupted_save(path, prior)
    position_ids = (observation.position_id for point in references.points for observation in point.observations)
    require_known_positions(root, position_ids, scans=scans)
    return references
