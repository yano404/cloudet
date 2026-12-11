"""Objects, their faces and each face's sources (``objects/objects.json``).

An object groups the faces of one item, such as a fixture, floor, or rail. A face
has the photogrammetry points on it (names) and, per scan, where its LLP points come from:

- a **Mark face** — an explicitly assigned Register plane, identified by scan, group ID and plane index.
- a **pick** (Measure's P) — the source-cloud vertex numbers selected on one scan. Picks from the same
  scan on one face are joined by taking their union.

Faces detached from an object are **unassigned**. Face names are unique within an object, or within the
unassigned list. Face IDs are unique across the project.
Every change made by hand (rename, move, split, a value typed) is kept in ``edits`` with when and the value
before. The picks' regions are files named by their content (``picks/<sha256>.npy``): written before the JSON that
points to them, never overwritten (the same name is the same content), checked against the JSON's count and
digest when read; files no JSON points to any more are removed only after the JSON is renamed into place. So a
save stopped half way leaves the old objects.json with the regions it points to. The JSON is written whole
(temporary file, flushed, synced, renamed). What must hold across faces (ids unique ignoring case, a
photogrammetry name on one face, one pick per face and scan, a Register plane in one face) is checked by
:meth:`Objects.problems`; the changes are checked before anything is changed.
"""

from __future__ import annotations

from copy import deepcopy
import math
import warnings

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from cloudet.data.files import content_digest, project_writer, write_atomic
from cloudet.data.records import preserve_legacy_record
from cloudet.data.formats import OBJECTS, load_payload, store_payload

__all__ = ["OBJECTS_VERSION", "Face", "Obj", "Objects", "Source", "load_objects", "now", "objects_path",
           "save_objects"]

_PICK_FILE = re.compile(r"^[0-9a-f]{64}\.npy$")

OBJECTS_VERSION = 1


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _object_name(value):
    name = str(value).strip()
    if not name:
        raise ValueError("An object needs a name.")
    if name.casefold() == "unassigned":
        raise ValueError("Unassigned is reserved for faces without an object.")
    return name


def objects_path(root: str | Path) -> Path:
    return Path(root) / "objects" / "objects.json"


@dataclass(frozen=True)
class Source:
    """Where one scan's LLP points of a face come from: kind "mark" (scan, group_id, plane_index; ``fingerprint``
    of the saved plane) or "pick" (scan and its source-cloud vertex numbers). Older saved pick sources can also
    carry plane references for the legacy browser."""

    kind: str
    scan: str
    group_id: int | None = None
    plane_index: int = 0
    region: np.ndarray | None = field(default=None, compare=False, repr=False)
    refs: tuple = ()  # ((phase, group, plane_index, fingerprint), …)
    group: str | None = None  # a Mark face's group name when it was found (shown; the id is what is kept)
    fingerprint: str = ""  # the saved Mark plane fingerprint

    def __post_init__(self):
        if self.kind not in ("mark", "pick"):
            raise ValueError(f"a source is a Mark face or a pick, not {self.kind!r}")
        if self.kind == "mark" and self.group_id is None:
            raise ValueError(f"{self.scan}: a Mark face needs its group id")
        if self.kind == "pick" and self.region is None and not self.refs:
            raise ValueError(f"{self.scan}: a pick needs its region (vertex numbers) or a saved group it refers to")
        object.__setattr__(self, "refs", tuple((str(a), str(b), int(c), str(d)) for a, b, c, d in self.refs))
        if self.region is not None:
            r = np.asarray(self.region)
            if r.ndim != 1 or (r.size and (not np.issubdtype(r.dtype, np.integer) or r.min() < 0)):
                raise ValueError(f"{self.scan}: a pick's region is vertex numbers (non-negative integers)")
            object.__setattr__(self, "region", np.unique(r.astype(np.int64)))

    @property
    def mark_key(self) -> tuple | None:
        return (self.scan, self.group_id, self.plane_index) if self.kind == "mark" else None

    def label(self) -> str:
        if self.kind == "mark":
            g = self.group or f"group {self.group_id}"
            return f"{self.scan}: Mark {g}" + (f" p{self.plane_index}" if self.plane_index else "")
        parts = [f"{len(self.region):,} points"] if self.region is not None else []
        parts += [f"{ph} {g} p{k}" for ph, g, k, _fp in self.refs]
        return f"{self.scan}: P (" + " + ".join(parts) + ")"


@dataclass
class Face:
    id: str
    name: str
    direction: str | None = None
    photo: tuple = ()  # the photogrammetry points' names on it
    sources: list = field(default_factory=list)  # saved picks and explicitly assigned Mark faces
    made: dict = field(default_factory=dict)  # provenance for the face
    assumed_error_mm: float | None = None
    excluded_photo: tuple[str, ...] = ()

    def picks(self, scan: str | None = None) -> list[Source]:
        return [s for s in self.sources if s.kind == "pick" and (scan is None or s.scan == scan)]


@dataclass
class Obj:
    id: str
    name: str
    symbol: str | None = None
    faces: list = field(default_factory=list)


def _key(s: str) -> str:
    return str(s).casefold()


@dataclass
class Objects:
    objects: list = field(default_factory=list)
    unassigned: list = field(default_factory=list)  # faces no object holds
    proposals: list = field(default_factory=list)  # stepped faces' splits proposed, not applied
    edits: list = field(default_factory=list)  # every hand-made change: {"at", "op", "target", "before", "after"}
    origin: dict = field(default_factory=dict)  # document provenance
    _split_regions: dict[str, np.ndarray] = field(default_factory=dict, repr=False, compare=False)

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

    def new_face_id(self, base: str, *, also=()) -> str:
        """``base``, or ``base_2``, ``base_3``… — unique among the faces' ids ignoring case (and ``also``)."""
        used = {_key(f.id) for _o, f in self.faces()} | {_key(x) for x in also}
        nid, k = base, 2
        while _key(nid) in used:
            nid, k = f"{base}_{k}", k + 1
        return nid

    def _name_free(self, name: str, owner: Obj | None, *, but=()) -> str:
        name = str(name).strip()
        if not name:
            raise ValueError("a face needs a name")
        faces = owner.faces if owner is not None else self.unassigned
        if any(face.name == name and face.id not in but for face in faces):
            where = f"{owner.name} ({owner.id})" if owner is not None else "Unassigned"
            raise ValueError(f"a face named {name!r} already exists in {where}")
        return name

    def problems(self) -> list[str]:
        """What must hold across the faces and does not: ids unique ignoring case (objects, faces), face names
        unique within each object or Unassigned, a photogrammetry name on one face, one pick per face and scan, a Register plane in one face."""
        out = []
        for what, ids in (("object", [o.id for o in self.objects]), ("face", [f.id for _o, f in self.faces()])):
            seen = {}
            for i in ids:
                if _key(i) in seen:
                    out.append(f"two {what}s with one id (ignoring case): {seen[_key(i)]!r}, {i!r}")
                seen.setdefault(_key(i), i)
        names, photo, marks = {}, {}, {}
        for owner, f in self.faces():
            key = (owner.id if owner is not None else None, f.name)
            if key in names:
                where = f"{owner.name} ({owner.id})" if owner is not None else "Unassigned"
                out.append(f"two faces named {f.name!r} in {where}: {names[key]}, {f.id}")
            names.setdefault(key, f.id)
            for n in f.photo:
                if n in photo and photo[n] != f.id:
                    out.append(f"photogrammetry point {n} on two faces: {photo[n]}, {f.id}")
                photo.setdefault(n, f.id)
            assumed = f.assumed_error_mm
            if assumed is not None and (type(assumed) not in (int, float)
                                        or not math.isfinite(assumed) or assumed < 0):
                out.append(f"{f.id}: assumed error must be finite and non-negative")
            if (not isinstance(f.excluded_photo, (tuple, list))
                    or any(not isinstance(name, str) for name in f.excluded_photo)
                    or len(set(f.excluded_photo)) != len(f.excluded_photo)
                    or not set(f.excluded_photo) <= set(f.photo)):
                out.append(f"{f.id}: excluded points must be distinct photogrammetry points on this face")
            scans = [s.scan for s in f.picks()]
            for sid in sorted({x for x in scans if scans.count(x) > 1}):
                out.append(f"{f.id}: two picks of {sid} (one per face and scan, joined)")
            for s in f.sources:
                if s.kind == "mark":
                    if s.mark_key in marks and marks[s.mark_key] != f.id:
                        out.append(f"{s.scan} Mark {s.group or s.group_id} p{s.plane_index} in two faces: "
                                   f"{marks[s.mark_key]}, {f.id}")
                    elif s.mark_key in marks:
                        out.append(f"{f.id}: {s.scan} Mark {s.group or s.group_id} p{s.plane_index} twice")
                    marks.setdefault(s.mark_key, f.id)
        return out

    # ------------------------------------------------------------------ hand-made changes (kept in edits)

    def _edit(self, op: str, target: str, before, after, at: str | None) -> None:
        self.edits.append({"at": at or now(), "op": op, "target": target, "before": before, "after": after})

    def rename_object(self, oid: str, name: str, *, at: str | None = None) -> None:
        o = self.object(oid)
        name = _object_name(name)
        self._edit("rename object", oid, o.name, name, at)
        o.name = name

    def rename_face(self, fid: str, name: str, *, at: str | None = None) -> None:
        f = self.face(fid)
        name = self._name_free(name, self.owner(fid), but=(fid,))
        self._edit("rename face", fid, f.name, name, at)
        f.name = name

    def move_face(self, fid: str, oid: str | None, *, at: str | None = None) -> None:
        """Face ``fid`` to object ``oid`` (None: unassigned)."""
        f, src = self.face(fid), self.owner(fid)
        dst = None if oid is None else self.object(oid)
        if src is dst:
            return
        self._name_free(f.name, dst)
        (src.faces if src is not None else self.unassigned).remove(f)
        (dst.faces if dst is not None else self.unassigned).append(f)
        self._edit("move face", fid, None if src is None else src.id, oid, at)

    def assume_face_error(self, face_id: str, sigma_mm: float | None, *, at: str | None = None):
        """Record a manually assumed uncertainty or remove the assumption."""
        face = self.face(face_id)
        if face.assumed_error_mm != sigma_mm:
            self._edit("assume face error", face_id, face.assumed_error_mm, sigma_mm, at)
            face.assumed_error_mm = sigma_mm

    def set_face_photo_use(self, face_id: str, name: str, use: bool, *, at: str | None = None):
        """Retain the point assignment while changing its use in this face's fit."""
        face = self.face(face_id)
        if name not in face.photo:
            raise ValueError(f"{name} is no longer assigned to {face.name}.")
        before = name not in face.excluded_photo
        if before == use:
            return
        excluded = set(face.excluded_photo)
        if use:
            excluded.remove(name)
        else:
            excluded.add(name)
        face.excluded_photo = tuple(point for point in face.photo if point in excluded)
        self._edit("use photo point in face", face_id, {"point": name, "use": before}, {"point": name, "use": use}, at)

    def add_object(self, name: str, *, oid: str | None = None, at: str | None = None,
                   symbol: str | None = None) -> Obj:
        """Create an object with a name distinct from the unassigned group."""
        name = _object_name(name)
        oid = str(oid or name).strip()
        if not oid or any(_key(o.id) == _key(oid) for o in self.objects):
            raise ValueError(f"an object {oid!r} exists (ids are compared ignoring case)")
        o = Obj(oid, name, symbol)
        self.objects.append(o)
        self._edit("add object", oid, None, name, at)
        return o

    def add_face(self, face: Face, oid: str | None = None) -> Face:
        """``face`` (its id made unique, its name free) to object ``oid`` (None: unassigned)."""
        owner = self.object(oid) if oid is not None else None
        face.name = self._name_free(face.name, owner)
        face.id = self.new_face_id(face.id)
        (owner.faces if owner is not None else self.unassigned).append(face)
        return face

    def split_face(self, fid: str, parts: list, *, names: list | None = None, picks_to: int = 0,
                   at: str | None = None) -> list[Face]:
        """Face ``fid`` as faces of the photogrammetry names ``parts`` (each name in one part, all of them); its
        sources go to part ``picks_to`` (said in the edit: which part a pick belongs to is not known from here).
        Everything is checked first; on any error nothing is changed."""
        f, owner = self.face(fid), self.owner(fid)
        parts = [list(p) for p in parts]
        flat = [n for p in parts for n in p]
        if sorted(flat) != sorted(f.photo) or len(set(flat)) != len(flat) or len(parts) < 2 or any(not p for p in parts):
            raise ValueError(f"{fid}: the parts must share out its {len(f.photo)} photogrammetry points, each once")
        names = [f"{f.name}_{k + 1}" for k in range(len(parts))] if names is None else [str(n).strip() for n in names]
        if len(names) != len(parts):
            raise ValueError(f"{fid}: {len(parts)} parts need {len(parts)} names, not {len(names)}")
        names = [self._name_free(nm, owner, but=(fid,)) for nm in names]
        if len(set(names)) != len(names):
            raise ValueError(f"{fid}: the parts' names must differ")
        if not 0 <= int(picks_to) < len(parts):
            raise ValueError(f"{fid}: picks_to must be a part (0 … {len(parts) - 1})")
        new, ids = [], []
        for k, (p, nm) in enumerate(zip(parts, names)):
            nid = self.new_face_id(nm.replace(" ", "_"), also=ids) if _key(nm.replace(" ", "_")) != _key(fid) \
                else self.new_face_id(f"{fid}_{k + 1}", also=ids)
            ids.append(nid)
            new.append(Face(nid, nm, f.direction, tuple(sorted(p, key=lambda s: (len(s), s))),
                            list(f.sources) if k == picks_to else [], {"by": "split", "of": fid},
                            f.assumed_error_mm, tuple(n for n in f.excluded_photo if n in p)))
        home = owner.faces if owner is not None else self.unassigned
        i = home.index(f)
        regions = {}
        original = {"object_id": owner.id if owner is not None else None, "ordinal": i,
                    "face": deepcopy(_face_json(f, regions))}
        for name, region in regions.items():
            if name not in self._split_regions:
                self._split_regions[name] = region.copy()
        home[i:i + 1] = new  # all checked: one change
        self._edit("split face", fid, {"photo": list(f.photo), "name": f.name, "original": original},
                   {"faces": [g.id for g in new], "parts": [list(g.photo) for g in new], "picks_to": new[picks_to].id},
                   at)
        for pr in self.proposals:
            if pr.get("face") == fid and pr.get("status") == "proposed":
                same = sorted(map(sorted, pr["parts"])) == sorted(map(sorted, parts))
                pr["status"] = "applied" if same else "replaced by hand"
        return new

    def move_photo(self, name: str, fid: str, *, at: str | None = None, allow_unassigned: bool = False) -> None:
        """Photogrammetry point ``name`` (a sticker's) from its face to face ``fid``."""
        src, dst = self.face_of_photo(name), self.face(fid)
        if src is None and not allow_unassigned:
            raise KeyError(f"no face has the photogrammetry point {name!r}")
        if src is dst:
            return
        if src is not None:
            src.photo = tuple(n for n in src.photo if n != name)
            if name in src.excluded_photo:
                src.excluded_photo = tuple(n for n in src.excluded_photo if n != name)
                dst.excluded_photo = (*dst.excluded_photo, name)
        dst.photo = tuple(sorted((*dst.photo, name), key=lambda x: (len(x), x)))
        self._edit("move photogrammetry point", name, src.id if src else None, dst.id, at)
        for pr in self.proposals:  # a split proposed for the points as they were no longer shares these out
            if pr.get("face") in (src.id if src else None, dst.id) and pr.get("status") == "proposed":
                pr["status"] = "stale (a point moved)"

    def proposal(self, fid: str) -> dict | None:
        """The split proposed for face ``fid`` and not decided (None: none)."""
        return next((p for p in self.proposals if p.get("face") == fid and p.get("status") == "proposed"), None)

    def apply_proposal(self, fid: str, *, names: list | None = None, at: str | None = None) -> list[Face]:
        """The person confirms the split proposed for face ``fid`` (its parts as they were proposed)."""
        pr = self.proposal(fid)
        if pr is None:
            raise ValueError(f"{fid}: no split is proposed")
        return self.split_face(fid, pr["parts"], names=names, at=at)

    def reject_proposal(self, fid: str, *, at: str | None = None) -> None:
        """The person turns down the split proposed for face ``fid`` (it stays one face; the proposal is kept,
        marked rejected)."""
        pr = self.proposal(fid)
        if pr is None:
            raise ValueError(f"{fid}: no split is proposed")
        pr["status"] = "rejected"
        self._edit("reject split", fid, "proposed", "rejected", at)

    def undo_split(self, fid: str, *, at: str | None = None) -> Face:
        """The split of face ``fid`` taken back: its parts (still holding exactly the split's points, in one object)
        are one face again with the id and name it had; a proposal it applied is proposed again."""
        last = next((e for e in reversed(self.edits) if e.get("op") == "split face" and e.get("target") == fid), None)
        if last is None:
            raise ValueError(f"{fid} was not split")
        parts = [self.face(x) for x in last["after"]["faces"]]
        owners = {id(self.owner(f.id)) for f in parts}
        if len(owners) != 1:
            raise ValueError(f"{fid}: its parts are in different objects now; move them back first")
        if sorted(n for f in parts for n in f.photo) != sorted(last["before"]["photo"]):
            raise ValueError(f"{fid}: its parts' photogrammetry points changed since the split; move them back first")
        source_owner = self.owner(parts[0].id)
        source_home = source_owner.faces if source_owner is not None else self.unassigned
        whole, owner, ordinal = self._split_origin(last, parts, source_owner, source_home)
        home = owner.faces if owner is not None else self.unassigned
        part_ids = {part.id for part in parts}
        self._name_free(whole.name, owner, but=part_ids)
        previous_source, previous_home = list(source_home), list(home)
        source_home[:] = [f for f in source_home if f.id not in part_ids]
        home.insert(ordinal, whole)
        bad = self.problems()
        if bad:
            source_home[:] = previous_source
            home[:] = previous_home
            raise ValueError(f"{fid}: not one face again: " + "; ".join(bad))
        for pr in self.proposals:
            if pr.get("face") == fid and pr.get("status") == "applied":
                pr["status"] = "proposed"
        self._edit("undo split", fid, {"faces": [{"id": f.id, "name": f.name, "photo": list(f.photo),
                                                   "made": dict(f.made or {})} for f in parts]},
                   {"face": fid, "name": whole.name}, at)
        return whole

    def _split_origin(self, edit, parts, source_owner, source_home):
        original = edit["before"].get("original")
        if original is None:
            whole = Face(edit["target"], edit["before"]["name"], parts[0].direction, tuple(edit["before"]["photo"]),
                         [source for part in parts for source in part.sources],
                         {"by": "undo split", "of": [part.id for part in parts]})
            return whole, source_owner, min(source_home.index(part) for part in parts)
        original_sources = original["face"]["sources"]
        for part in parts:
            expected = original_sources if part.id == edit["after"]["picks_to"] else []
            if [_source_json(source, {}) for source in part.sources] != expected:
                raise ValueError(f"{part.name}: sources changed after the split. Review them before undoing it.")
            exclusions = set(original["face"].get("excluded_photo", ())) & set(part.photo)
            if set(part.excluded_photo) != exclusions or part.assumed_error_mm != original["face"].get("assumed_error_mm"):
                raise ValueError(f"{part.name}: Measure options changed after the split. Review them before undoing it.")
        ordinal = original["ordinal"]
        if type(ordinal) is not int or ordinal < 0 or original["face"]["id"] != edit["target"]:
            raise ValueError("the split history does not identify the original face and its position")
        owner = None if original["object_id"] is None else self.object(original["object_id"])
        return _face_from(original["face"], None, regions=self._split_regions), owner, ordinal


# ---------------------------------------------------------------------- the file


def _region_name(region: np.ndarray) -> tuple[str, str]:
    data = np.ascontiguousarray(region, dtype="<i8").tobytes()
    h = content_digest(data)
    return f"{h}.npy", h


def _source_json(s: Source, regions: dict) -> dict:
    d = {"kind": s.kind, "scan": s.scan}
    if s.kind == "mark":
        d.update(group_id=s.group_id, plane_index=s.plane_index, **({"group": s.group} if s.group else {}),
                 **({"fingerprint": s.fingerprint} if s.fingerprint else {}))
        return d
    if s.refs:
        d["refs"] = [{"phase": a, "group": b, "plane_index": c, **({"fingerprint": fp} if fp else {})}
                     for a, b, c, fp in s.refs]
    if s.region is not None:
        name, h = _region_name(s.region)
        regions[name] = s.region
        d["region"] = {"file": f"picks/{name}", "n": int(len(s.region)), "sha256": h}
    return d


def _face_json(f: Face, regions: dict) -> dict:
    d = {"id": f.id, "name": f.name}
    if f.direction:
        d["direction"] = f.direction
    d["photo"] = list(f.photo)
    d["sources"] = [_source_json(s, regions) for s in f.sources]
    if f.made:
        d["made"] = dict(f.made)
    if f.assumed_error_mm is not None:
        d["assumed_error_mm"] = f.assumed_error_mm
    if f.excluded_photo:
        d["excluded_photo"] = list(f.excluded_photo)
    return d


def to_json(objs: Objects, regions: dict | None = None) -> dict:
    regions = {} if regions is None else regions
    regions.update(objs._split_regions)
    return {
        "version": OBJECTS_VERSION, "units": "mm",
        **({"origin": dict(objs.origin)} if objs.origin else {}),
        "objects": [{"id": o.id, "name": o.name, **({"symbol": o.symbol} if o.symbol else {}),
                     "faces": [_face_json(f, regions) for f in o.faces]} for o in objs.objects],
        "unassigned": [_face_json(f, regions) for f in objs.unassigned],
        "proposals": [dict(p) for p in objs.proposals],
        "edits": [dict(e) for e in objs.edits],
    }


def _write_new(path: Path, write) -> None:
    write_atomic(path, write, sync=True)


def _pick_attachments(path: Path):
    document = load_payload(path, OBJECTS)
    faces = [*document.get("unassigned", ())]
    for obj in document.get("objects", ()):
        faces.extend(obj.get("faces", ()))
    faces.extend(_split_faces(document.get("edits", ())))
    return sorted({path.parent / source["region"]["file"] for face in faces
                   for source in face.get("sources", ()) if source.get("region")})


def save_objects(root: str | Path, objs: Objects) -> Path:
    """Write ``objects/objects.json``: the regions not there yet first (named by content, never overwritten),
    then the JSON (temporary file, synced, renamed), then the regions no longer pointed to are removed. Refused
    while :meth:`Objects.problems` finds any."""
    bad = objs.problems()
    if bad:
        raise ValueError("objects not saved: " + "; ".join(bad))
    path = objects_path(root)
    picks = path.parent / "picks"
    regions: dict = {}
    doc = to_json(objs, regions)
    with project_writer(root):
        preserve_legacy_record(path, OBJECTS, attachments=lambda: _pick_attachments(path))
        picks.mkdir(parents=True, exist_ok=True)
        for name, region in regions.items():
            if not (picks / name).is_file():
                _write_new(picks / name, lambda fh, r=region: np.save(fh, np.ascontiguousarray(r, dtype="<i8")))
        store_payload(path, OBJECTS, doc, root=root)
        from cloudet.data.osfiles import glob_files

        for f in list(glob_files(picks, "*.npy")):  # after the rename: the old JSON's regions are not needed now
            if _PICK_FILE.match(f.name) and f.name not in regions:
                try:
                    f.unlink()
                except OSError as error:
                    warnings.warn(f"could not remove unused Pick region: {error}", stacklevel=2)
    return path


def _source_from(d: dict, base: Path | None, where: str, regions=None) -> Source:
    if d.get("kind") == "mark":
        return Source("mark", str(d["scan"]), int(d["group_id"]), int(d.get("plane_index", 0)), group=d.get("group"),
                      fingerprint=str(d.get("fingerprint", "")))
    if d.get("kind") != "pick":
        raise ValueError(f"{where}: a source is a Mark face or a pick, not {d.get('kind')!r}")
    refs = tuple((str(r["phase"]), str(r["group"]), int(r.get("plane_index", 0)), str(r.get("fingerprint", "")))
                 for r in d.get("refs") or ())
    region = None
    if d.get("region") is not None:
        rec = d["region"]
        name = Path(rec["file"]).name
        path = base / rec["file"] if base is not None else None
        if regions is not None:
            region = regions.get(name)
        elif path is not None and path.is_file():
            region = np.load(path)
        if region is None:
            raise ValueError(f"{where}: the pick's region {rec['file']} is missing")
        expected, digest = _region_name(region)
        if len(region) != int(rec["n"]) or digest != rec.get("sha256") or name != expected:
            raise ValueError(f"{where}: the pick's region {rec['file']} is not the one objects.json was written with")
    return Source("pick", str(d["scan"]), region=region, refs=refs)


def _face_from(d: dict, base: Path | None, *, regions=None) -> Face:
    excluded = d.get("excluded_photo", [])
    if not isinstance(excluded, list):
        raise ValueError(f"face {d['id']}: excluded_photo must be an array")
    return Face(str(d["id"]), str(d["name"]), d.get("direction"), tuple(d.get("photo") or ()),
                [_source_from(s, base, f"face {d['id']}", regions) for s in d.get("sources") or ()],
                dict(d.get("made") or {}),
                d.get("assumed_error_mm"), tuple(excluded))


def _split_faces(edits):
    for edit in edits:
        original = (edit.get("before") or {}).get("original") if edit.get("op") == "split face" else None
        if original is not None:
            yield original["face"]


def from_json(doc: dict, base: Path) -> Objects:
    """The objects of ``doc`` (regions read from ``base``); refused when what must hold across faces does not."""
    if int(doc.get("version", 1)) > OBJECTS_VERSION:
        raise ValueError(f"objects.json version {doc.get('version')} is newer than this cloudet reads")
    objs = Objects(
        [Obj(str(o["id"]), str(o["name"]), o.get("symbol"), [_face_from(f, base) for f in o.get("faces") or ()])
         for o in doc.get("objects") or ()],
        [_face_from(f, base) for f in doc.get("unassigned") or ()],
        [dict(p) for p in doc.get("proposals") or ()], [dict(e) for e in doc.get("edits") or ()],
        dict(doc.get("origin") or {}))
    for face in _split_faces(objs.edits):
        _face_json(_face_from(face, base), objs._split_regions)
    bad = objs.problems()
    if bad:
        raise ValueError("objects.json: " + "; ".join(bad))
    return objs


def load_objects(root: str | Path) -> Objects | None:
    """``objects/objects.json``, or None when the project has none yet."""
    path = objects_path(root)
    if not path.is_file():
        return None
    return from_json(load_payload(path, OBJECTS), path.parent)
