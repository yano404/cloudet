"""Objects, their faces and each face's sources (``objects/objects.json``).

An object has no kind: it is the faces seen of one thing (a detector, the chamber, the floor, a rail). A face
has the photogrammetry points on it (names) and, per scan, where its LLP points come from:

- a **Mark face** — a plane of a Register group: (scan, group_id, plane_index). Given to a face by its stickers
  (:func:`cloudet.objects.assign.assign_mark_faces`), never by hand; not written in the file (worked out from
  the groups, the markers and the matches each time they are read: design note §3.2). Only those migrated from
  faces.json (a Register name given by a person) are kept, marked so (report.md, open points).
- a **pick** (Measure's P) — (scan, region): the source-cloud vertex numbers picked. One per face and scan: a
  second pick of the same scan is joined to it (union: no point counted twice).

Faces no object holds are **unassigned** (a P that went to no face, a face of faces.json not tied to one).
Every change made by hand (rename, move, split, a value typed) is kept in ``edits`` with when and the value
before. The file is written whole (temporary file, flushed, renamed), its picks' regions beside it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

__all__ = ["OBJECTS_VERSION", "Face", "Obj", "Objects", "Source", "load_objects", "now", "objects_path",
           "save_objects"]

OBJECTS_VERSION = 1


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def objects_path(root: str | Path) -> Path:
    return Path(root) / "objects" / "objects.json"


@dataclass(frozen=True)
class Source:
    """Where one scan's LLP points of a face come from: kind "mark" (scan, group_id, plane_index) or "pick"
    (scan, region: the source-cloud vertex numbers, or ``ref`` — a saved Measure group's plane they are read
    from: {"phase", "group", "plane_index"}, as faces.json's members are migrated)."""

    kind: str
    scan: str
    group_id: int | None = None
    plane_index: int = 0
    region: np.ndarray | None = field(default=None, compare=False, repr=False)
    ref: tuple | None = None  # ("measure", group name, plane_index)
    group: str | None = None  # a Mark face's group name when it was found (shown; the id is what is kept)

    def __post_init__(self):
        if self.kind not in ("mark", "pick"):
            raise ValueError(f"a source is a Mark face or a pick, not {self.kind!r}")
        if self.kind == "pick" and self.region is None and self.ref is None:
            raise ValueError(f"{self.scan}: a pick needs its region (vertex numbers) or a saved group it refers to")
        if self.region is not None:
            object.__setattr__(self, "region", np.unique(np.asarray(self.region, dtype=np.int64)))

    @property
    def n_points(self) -> int | None:
        return None if self.region is None else int(len(self.region))

    def label(self) -> str:
        if self.kind == "mark":
            g = self.group or f"group {self.group_id}"
            return f"{self.scan}: Mark {g}" + (f" p{self.plane_index}" if self.plane_index else "")
        if self.region is not None:
            return f"{self.scan}: P ({len(self.region):,} points)"
        return f"{self.scan}: P (measure {self.ref[1]} p{self.ref[2]})"


@dataclass
class Face:
    id: str
    name: str
    direction: str | None = None
    photo: tuple = ()  # the photogrammetry points' names on it
    sources: list = field(default_factory=list)  # picks, and Mark faces given by name in faces.json (migrated);
    # the Mark faces given by their stickers are worked out each time (assign.py), not kept here
    made: dict = field(default_factory=dict)  # how it came to be: {"by": "photo-names" | "pick" | "faces.json" | "split", …}

    def picks(self, scan: str | None = None) -> list[Source]:
        return [s for s in self.sources if s.kind == "pick" and (scan is None or s.scan == scan)]


@dataclass
class Obj:
    id: str
    name: str
    symbol: str | None = None
    faces: list = field(default_factory=list)


@dataclass
class Objects:
    objects: list = field(default_factory=list)
    unassigned: list = field(default_factory=list)  # faces no object holds
    proposals: list = field(default_factory=list)  # stepped faces' splits proposed, not applied (photo.py)
    edits: list = field(default_factory=list)  # every hand-made change: {"at", "op", "target", "before", "after"}

    # ------------------------------------------------------------------ finding

    def object(self, oid: str) -> Obj:
        hit = next((o for o in self.objects if o.id == oid), None)
        if hit is None:
            raise KeyError(f"no object {oid!r}")
        return hit

    def faces(self) -> list[tuple[Obj | None, Face]]:
        """Every face with the object holding it (None: unassigned)."""
        return [(o, f) for o in self.objects for f in o.faces] + [(None, f) for f in self.unassigned]

    def face(self, fid: str) -> Face:
        hit = next((f for _o, f in self.faces() if f.id == fid), None)
        if hit is None:
            raise KeyError(f"no face {fid!r}")
        return hit

    def owner(self, fid: str) -> Obj | None:
        return next((o for o, f in self.faces() if f.id == fid), None)

    def face_of_photo(self, name: str) -> Face | None:
        return next((f for _o, f in self.faces() if name in f.photo), None)

    def new_face_id(self, base: str) -> str:
        used = {f.id for _o, f in self.faces()}
        if base not in used:
            return base
        k = 2
        while f"{base}_{k}" in used:
            k += 1
        return f"{base}_{k}"

    # ------------------------------------------------------------------ hand-made changes (kept in edits)

    def _edit(self, op: str, target: str, before, after, at: str | None) -> None:
        self.edits.append({"at": at or now(), "op": op, "target": target, "before": before, "after": after})

    def rename_object(self, oid: str, name: str, *, at: str | None = None) -> None:
        o = self.object(oid)
        name = str(name).strip()
        if not name:
            raise ValueError("an object needs a name")
        self._edit("rename object", oid, o.name, name, at)
        o.name = name

    def rename_face(self, fid: str, name: str, *, at: str | None = None) -> None:
        f = self.face(fid)
        name = str(name).strip()
        if not name:
            raise ValueError("a face needs a name")
        if any(g.name == name and g.id != fid for _o, g in self.faces()):
            raise ValueError(f"another face is named {name!r}")
        self._edit("rename face", fid, f.name, name, at)
        f.name = name

    def move_face(self, fid: str, oid: str | None, *, at: str | None = None) -> None:
        """Face ``fid`` to object ``oid`` (None: unassigned)."""
        f, src = self.face(fid), self.owner(fid)
        dst = None if oid is None else self.object(oid)
        if src is dst:
            return
        (src.faces if src is not None else self.unassigned).remove(f)
        (dst.faces if dst is not None else self.unassigned).append(f)
        self._edit("move face", fid, None if src is None else src.id, oid, at)

    def add_object(self, name: str, *, oid: str | None = None, at: str | None = None) -> Obj:
        oid = oid or name
        if any(o.id == oid for o in self.objects):
            raise ValueError(f"an object {oid!r} exists")
        o = Obj(oid, str(name))
        self.objects.append(o)
        self._edit("add object", oid, None, name, at)
        return o

    def split_face(self, fid: str, parts: list, *, names: list | None = None, picks_to: int = 0,
                   at: str | None = None) -> list[Face]:
        """Face ``fid`` as faces of the photogrammetry names ``parts`` (each name in one part, all of them); its
        picks go to part ``picks_to`` (said in the edit: which part a pick belongs to is not known from here)."""
        f, owner = self.face(fid), self.owner(fid)
        flat = [n for p in parts for n in p]
        if sorted(flat) != sorted(f.photo) or len(set(flat)) != len(flat) or len(parts) < 2 or any(not p for p in parts):
            raise ValueError(f"{fid}: the parts must share out its {len(f.photo)} photogrammetry points, each once")
        names = names or [f"{f.name}_{k + 1}" for k in range(len(parts))]
        home = owner.faces if owner is not None else self.unassigned
        i = home.index(f)
        used = {g.id for _o, g in self.faces()} - {fid}
        new = []
        for k, (p, nm) in enumerate(zip(parts, names)):
            base = str(nm).strip().replace(" ", "_") or f"{f.id}_{k + 1}"
            nid, j = base, 2
            while nid in used:
                nid, j = f"{base}_{j}", j + 1
            used.add(nid)
            new.append(Face(nid, nm, f.direction, tuple(sorted(p, key=lambda s: (len(s), s))),
                            list(f.sources) if k == picks_to else [], {"by": "split", "of": fid}))
        home[i:i + 1] = new
        self._edit("split face", fid, {"photo": list(f.photo)},
                   {"faces": [g.id for g in new], "parts": [list(g.photo) for g in new], "picks_to": new[picks_to].id},
                   at)
        for pr in self.proposals:
            if pr.get("face") == fid and pr.get("status") == "proposed":
                same = sorted(map(sorted, pr["parts"])) == sorted(map(sorted, parts))
                pr["status"] = "applied" if same else "replaced by hand"
        return new


# ---------------------------------------------------------------------- the file


def _source_json(s: Source, picks_dir: Path, rel: str, face_id: str, write: bool) -> dict:
    d = {"kind": s.kind, "scan": s.scan}
    if s.kind == "mark":
        d.update(group_id=s.group_id, plane_index=s.plane_index, **({"group": s.group} if s.group else {}))
        return d
    if s.ref is not None:
        d["ref"] = {"phase": s.ref[0], "group": s.ref[1], "plane_index": s.ref[2]}
    if s.region is not None:
        name = f"{face_id}__{s.scan}.npy"
        if write:
            tmp = picks_dir / (name + ".writing")
            with open(tmp, "wb") as fh:
                np.save(fh, s.region)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, picks_dir / name)
        d["region"] = {"file": f"{rel}/{name}", "n": int(len(s.region))}
    return d


def _face_json(f: Face, picks_dir: Path, rel: str, write: bool) -> dict:
    d = {"id": f.id, "name": f.name}
    if f.direction:
        d["direction"] = f.direction
    d["photo"] = list(f.photo)
    d["sources"] = [_source_json(s, picks_dir, rel, f.id, write) for s in f.sources]
    if f.made:
        d["made"] = dict(f.made)
    return d


def to_json(objs: Objects, root: str | Path | None = None, *, write_regions: bool = False) -> dict:
    picks_dir = Path(root) / "objects" / "picks" if root is not None else Path(".")
    if write_regions:
        picks_dir.mkdir(parents=True, exist_ok=True)
    rel = "picks"
    return {
        "version": OBJECTS_VERSION, "units": "mm",
        "objects": [{"id": o.id, "name": o.name, **({"symbol": o.symbol} if o.symbol else {}),
                     "faces": [_face_json(f, picks_dir, rel, write_regions) for f in o.faces]} for o in objs.objects],
        "unassigned": [_face_json(f, picks_dir, rel, write_regions) for f in objs.unassigned],
        "proposals": [dict(p) for p in objs.proposals],
        "edits": [dict(e) for e in objs.edits],
    }


def save_objects(root: str | Path, objs: Objects) -> Path:
    """Write ``objects/objects.json`` whole (its picks' regions in ``objects/picks/`` first)."""
    path = objects_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = to_json(objs, root, write_regions=True)
    tmp = path.with_name(path.name + ".writing")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _source_from(d: dict, base: Path, where: str) -> Source:
    if d.get("kind") == "mark":
        return Source("mark", str(d["scan"]), int(d["group_id"]), int(d.get("plane_index", 0)), group=d.get("group"))
    ref = d.get("ref")
    region = None
    if d.get("region") is not None:
        f = base / d["region"]["file"]
        if not f.is_file():
            raise ValueError(f"{where}: the pick's region {d['region']['file']} is missing")
        region = np.load(f)
    return Source("pick", str(d["scan"]), region=region,
                  ref=None if ref is None else (str(ref["phase"]), str(ref["group"]), int(ref.get("plane_index", 0))))


def _face_from(d: dict, base: Path) -> Face:
    return Face(str(d["id"]), str(d["name"]), d.get("direction"), tuple(d.get("photo") or ()),
                [_source_from(s, base, f"face {d['id']}") for s in d.get("sources") or ()], dict(d.get("made") or {}))


def from_json(doc: dict, base: Path) -> Objects:
    if int(doc.get("version", 1)) > OBJECTS_VERSION:
        raise ValueError(f"objects.json version {doc.get('version')} is newer than this cloudet reads")
    objs = Objects(
        [Obj(str(o["id"]), str(o["name"]), o.get("symbol"), [_face_from(f, base) for f in o.get("faces") or ()])
         for o in doc.get("objects") or ()],
        [_face_from(f, base) for f in doc.get("unassigned") or ()],
        [dict(p) for p in doc.get("proposals") or ()], [dict(e) for e in doc.get("edits") or ()])
    ids = [f.id for _o, f in objs.faces()]
    if len(ids) != len(set(ids)):
        raise ValueError("objects.json: two faces have one id")
    return objs


def load_objects(root: str | Path) -> Objects | None:
    """``objects/objects.json``, or None when the project has none yet."""
    path = objects_path(root)
    if not path.is_file():
        return None
    return from_json(json.loads(path.read_text(encoding="utf-8")), path.parent)
