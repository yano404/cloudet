"""Apply and validate edits to an object's faces and source assignments."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import math
from uuid import uuid4

import numpy as np

from cloudet.data.constants import MAX_ASSUMED_FACE_ERROR_MM
from cloudet.data.face_decisions import FaceDecisions
from cloudet.data.files import FileVersion
from cloudet.data.object_face_records import face_from_record, face_to_record, source_to_record
from cloudet.data.object_faces import Face, Obj, unique_photo_names
from cloudet.data.records import edit_entry


def _object_name(value):
    name = str(value).strip()
    if not name:
        raise ValueError("An object needs a name.")
    if name.casefold() == "unassigned":
        raise ValueError("Unassigned is reserved for faces without an object.")
    return name


def available_object_name(value, existing):
    """Normalize a name and reject duplicates ignoring letter case."""
    name = _object_name(value)
    if any(other.casefold() == name.casefold() for other in existing):
        raise ValueError(f"an object named {name!r} already exists")
    return name


def _key(s: str) -> str:
    return str(s).casefold()



def assumed_face_error(sigma_mm):
    """Validate a manual position uncertainty and treat zero as no assumption."""
    if sigma_mm is None:
        return None
    if (type(sigma_mm) not in (int, float) or not math.isfinite(sigma_mm)
            or not 0 <= sigma_mm <= MAX_ASSUMED_FACE_ERROR_MM):
        raise ValueError(f"Enter a position uncertainty from 0 to {MAX_ASSUMED_FACE_ERROR_MM:g} mm.")
    return sigma_mm or None


@dataclass(frozen=True)
class ObjectScope:
    """One object's faces, or the faces without an owner."""

    owner: Obj | None
    faces: tuple[Face, ...]

    @property
    def identity(self):
        """Identify the group of faces independently of its displayed name."""
        return self.owner.id if self.owner is not None else None

    @property
    def name(self):
        """Name the group in the catalogue."""
        return self.owner.name if self.owner is not None else "Unassigned"


@dataclass
class Objects:
    objects: list = field(default_factory=list)
    unassigned: list = field(default_factory=list)  # faces no object holds
    proposals: list = field(default_factory=list)  # stepped faces' splits proposed, not applied
    edits: list = field(default_factory=list)  # every hand-made change: {"at", "op", "target", "before", "after"}
    origin: dict = field(default_factory=dict)  # document provenance
    # Attachments referenced by saved split history, including faces since removed.
    split_regions: dict[str, np.ndarray] = field(default_factory=dict, repr=False, compare=False)
    saved_version: FileVersion | None = field(default=None, repr=False, compare=False)
    photo_assignment_methods: dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)

    # ------------------------------------------------------------------ finding

    def object(self, oid: str) -> Obj:
        hit = next((o for o in self.objects if o.id == oid), None)
        if hit is None:
            raise KeyError(f"no object {oid!r}")
        return hit

    def faces(self) -> list[tuple[Obj | None, Face]]:
        """Every face with the object holding it (None: unassigned)."""
        return [(o, f) for o in self.objects for f in o.faces] + [(None, f) for f in self.unassigned]

    def scopes(self, *, include_empty=False):
        """List objects in catalogue order followed by the unassigned faces."""
        scopes = [ObjectScope(owner, tuple(owner.faces)) for owner in self.objects]
        if self.unassigned or include_empty:
            scopes.append(ObjectScope(None, tuple(self.unassigned)))
        return scopes

    def face(self, fid: str) -> Face:
        hit = next((f for _o, f in self.faces() if f.id == fid), None)
        if hit is None:
            raise KeyError(f"no face {fid!r}")
        return hit

    def owner(self, fid: str) -> Obj | None:
        return next((o for o, f in self.faces() if f.id == fid), None)

    def face_of_photo(self, name: str) -> Face | None:
        return next((f for _o, f in self.faces() if name in f.photo), None)

    def allocate_face_id(self, base: str | None = None) -> str:
        """Allocate a face ID, or check an explicit identity supplied by the caller."""
        if base is None:
            return f"face-{uuid4().hex}"
        used = {_key(face.id) for _, face in self.faces()}
        nid, k = base, 2
        while _key(nid) in used:
            nid, k = f"{base}_{k}", k + 1
        return nid

    def _name_free(self, name: str, owner: Obj | None, *, but=()) -> str:
        name = str(name).strip()
        if not name:
            raise ValueError("a face needs a name")
        if self.face_name_taken(name, owner, excluding=but):
            where = f"{owner.name} ({owner.id})" if owner is not None else "Unassigned"
            raise ValueError(f"a face named {name!r} already exists in {where}")
        return name

    def face_name_taken(self, name, owner, *, excluding=()):
        """Check a name in its one owning object or the Unassigned group."""
        faces = owner.faces if owner is not None else self.unassigned
        return any(face.name == name and face.id not in excluding for face in faces)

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
            for n in unique_photo_names(f.photo):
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
                        out.append(f"{s.label()} in two faces: "
                                   f"{marks[s.mark_key]}, {f.id}")
                    elif s.mark_key in marks:
                        out.append(f"{f.id}: {s.label()} twice")
                    marks.setdefault(s.mark_key, f.id)
        return out

    # ------------------------------------------------------------------ hand-made changes (kept in edits)

    def record_pick_device(self, face_id: str, scan_counts: dict[str, int], backend: str) -> None:
        """Record which device supplied new point indices for one saved Pick."""
        self.edits.append(edit_entry("pick region", face_id, None, {"scans": scan_counts, "compute_backend": backend}, None))

    def rename_object(self, oid: str, name: str, *, at: str | None = None, record_edit=True) -> None:
        o = self.object(oid)
        name = available_object_name(name, (item.name for item in self.objects if item.id != oid))
        if record_edit:
            self.edits.append(edit_entry("rename object", oid, o.name, name, at))
        o.name = name

    def rename_face(self, fid: str, name: str, *, at: str | None = None, record_edit=True) -> None:
        f = self.face(fid)
        name = self._name_free(name, self.owner(fid), but=(fid,))
        if record_edit:
            self.edits.append(edit_entry("rename face", fid, f.name, name, at))
        f.name = name

    def delete_face(self, fid: str, *, at: str | None = None, record_edit=True) -> None:
        """Remove the selected face and its assignments from the catalogue."""
        face, owner = self.face(fid), self.owner(fid)
        (owner.faces if owner is not None else self.unassigned).remove(face)
        self.proposals = [proposal for proposal in self.proposals if proposal.get("face") != fid]
        if record_edit:
            self.edits.append(edit_entry("delete face", fid, face.name, None, at))

    def move_face(self, fid: str, oid: str | None, *, at: str | None = None, record_edit=True) -> None:
        """Face ``fid`` to object ``oid`` (None: unassigned)."""
        f, src = self.face(fid), self.owner(fid)
        dst = None if oid is None else self.object(oid)
        if src is dst:
            return
        self._name_free(f.name, dst)
        (src.faces if src is not None else self.unassigned).remove(f)
        (dst.faces if dst is not None else self.unassigned).append(f)
        if record_edit:
            self.edits.append(edit_entry("move face", fid, None if src is None else src.id, oid, at))

    def assume_face_error(self, face_id: str, sigma_mm: float | None, *, at: str | None = None, record_edit=True):
        """Record a manually assumed uncertainty or remove the assumption."""
        sigma_mm = assumed_face_error(sigma_mm)
        face = self.face(face_id)
        if face.assumed_error_mm != sigma_mm:
            if record_edit:
                self.edits.append(edit_entry("assume face error", face_id, face.assumed_error_mm, sigma_mm, at))
            face.assumed_error_mm = sigma_mm

    def set_face_photo_use(self, face_id: str, name: str, use: bool, *, at: str | None = None, record_edit=True):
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
        if record_edit:
            self.edits.append(edit_entry("use photo point in face", face_id, {"point": name, "use": before}, {"point": name, "use": use}, at))

    @staticmethod
    def allocate_object_id():
        """Issue an object identity independently of its name or photo symbol."""
        return f"object-{uuid4().hex}"

    def add_object(self, name: str, *, oid: str | None = None, at: str | None = None,
                   symbol: str | None = None, record_edit=True) -> Obj:
        """Create an object with an available name."""
        name = available_object_name(name, (item.name for item in self.objects))
        oid = str(oid or name).strip()
        if not oid or any(_key(o.id) == _key(oid) for o in self.objects):
            raise ValueError(f"an object {oid!r} exists (ids are compared ignoring case)")
        o = Obj(oid, name, symbol)
        self.objects.append(o)
        if record_edit:
            self.edits.append(edit_entry("add object", oid, None, name, at))
        return o

    def add_face(self, face: Face, oid: str | None = None) -> Face:
        """``face`` (its id made unique, its name free) to object ``oid`` (None: unassigned)."""
        owner = self.object(oid) if oid is not None else None
        face.name = self._name_free(face.name, owner)
        face.id = self.allocate_face_id(face.id)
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
        new = []
        for index, (points, name) in enumerate(zip(parts, names)):
            carries_scans = index == picks_to
            choices = _split_photo_choices(f.decisions, points, carries_scans)
            new.append(Face(self.allocate_face_id(), name, f.direction, tuple(sorted(points, key=lambda item: (len(item), item))),
                            list(f.sources) if carries_scans else [], {"by": "split", "of": fid},
                            f.assumed_error_mm, tuple(point for point in f.excluded_photo if point in points), choices))
        self.replace_with_split(fid, new, picks_to=new[picks_to].id, at=at)
        for pr in self.proposals:
            if pr.get("face") == fid and pr.get("status") == "proposed":
                same = sorted(map(sorted, pr["parts"])) == sorted(map(sorted, parts))
                pr["status"] = "applied" if same else "replaced by hand"
        return new

    def replace_with_split(self, fid, parts, *, picks_to=None, at=None):
        """Publish prepared parts in place of a face and retain its undo record."""
        face, owner = self.face(fid), self.owner(fid)
        if len(parts) < 2 or sorted(name for part in parts for name in part.photo) != sorted(face.photo):
            raise ValueError(f"{face.name}: a split must keep all photogrammetry points, each once")
        home = owner.faces if owner is not None else self.unassigned
        ordinal = home.index(face)
        regions = {}
        original = {"object_id": owner.id if owner is not None else None, "ordinal": ordinal,
                    "face": deepcopy(face_to_record(face, regions))}
        result = {"faces": [part.id for part in parts], "parts": [list(part.photo) for part in parts]}
        result["records"] = {part.id: face_to_record(part, regions) for part in parts}
        if picks_to is not None:
            result["picks_to"] = picks_to
        home[ordinal:ordinal + 1] = parts
        problems = self.problems()
        if problems:
            home[ordinal:ordinal + len(parts)] = [face]
            raise ValueError("The split cannot be saved: " + "; ".join(problems))
        for name, region in regions.items():
            if name not in self.split_regions:
                self.split_regions[name] = region.copy()
        previous = {"photo": list(face.photo), "name": face.name, "original": original}
        self.edits.append(edit_entry("split face", fid, previous, result, at))

    def move_photo(self, name: str, fid: str, *, at: str | None = None, allow_unassigned: bool = False,
                   from_mark: tuple[str, int] | None = None) -> None:
        """Move a photogrammetry point and retain its edit in the catalogue."""
        previous = self.face_of_photo(name)
        if previous is not None and previous.id == fid:
            return
        self.place_photo(name, fid, allow_unassigned=allow_unassigned)
        if from_mark is None:
            self.edits.append(edit_entry("move photogrammetry point", name, previous.id if previous else None, fid, at))
            self.photo_assignment_methods[name] = "hand"
        else:
            entry = edit_entry("assign photogrammetry from Mark plane", name, None, fid, at)
            self.edits.append({**entry, "mark": list(from_mark)})

    def place_photo(self, name: str, fid: str, *, allow_unassigned: bool = False) -> None:
        """Move a photogrammetry point and invalidate splits based on the old membership."""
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
        self.edits.append(edit_entry("reject split", fid, "proposed", "rejected", at))

    def undo_split(self, fid: str, *, expected_part=None, at: str | None = None) -> Face:
        """The split of face ``fid`` taken back: its parts (still holding exactly the split's points, in one object)
        are one face again with the id and name it had; a proposal it applied is proposed again."""
        pending = []
        for edit in self.edits:
            if edit.get("target") != fid:
                continue
            if edit.get("op") == "split face":
                pending.append(edit)
            elif edit.get("op") == "undo split" and pending:
                pending.pop()
        last = pending[-1] if pending else None
        if last is None:
            raise ValueError(f"{fid} was not split")
        part_ids = last["after"]["faces"]
        if expected_part is not None and expected_part not in part_ids:
            raise ValueError("This split changed.")
        parts = [self.face(part_id) for part_id in part_ids]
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
        previous = [{"id": part.id, "name": part.name, "photo": list(part.photo), "made": dict(part.made or {})}
                    for part in parts]
        self.edits.append(edit_entry("undo split", fid, {"faces": previous}, {"face": fid, "name": whole.name}, at))
        return whole

    def _split_origin(self, edit, parts, source_owner, source_home):
        original = edit["before"].get("original")
        if original is None:
            whole = Face(edit["target"], edit["before"]["name"], parts[0].direction, tuple(edit["before"]["photo"]),
                         [source for part in parts for source in part.sources],
                         {"by": "undo split", "of": [part.id for part in parts]})
            return whole, source_owner, min(source_home.index(part) for part in parts)
        ordinal = original["ordinal"]
        if type(ordinal) is not int or ordinal < 0 or original["face"]["id"] != edit["target"]:
            raise ValueError("the split history does not identify the original face and its position")
        owner = None if original["object_id"] is None else self.object(original["object_id"])
        restored = face_from_record(original["face"], None, regions=self.split_regions)
        records = edit["after"].get("records")
        if records is None or "picks_to" in edit["after"]:
            _check_split_sources(edit, parts, original["face"])
        else:
            _restore_split_exclusions(restored, parts, records)
        return restored, owner, ordinal


def _check_split_sources(edit, parts, original):
    """Check a photo split that assigned all source records to one part."""
    recorded_parts = edit["after"].get("records")
    for part in parts:
        expected = original["sources"] if part.id == edit["after"]["picks_to"] else []
        if [source_to_record(source, {}) for source in part.sources] != expected:
            raise ValueError(f"{part.name}: sources changed after the split.")
        exclusions = set(original.get("excluded_photo", ())) & set(part.photo)
        if set(part.excluded_photo) != exclusions or part.assumed_error_mm != original.get("assumed_error_mm"):
            raise ValueError(f"{part.name}: Measure options changed after the split.")
        if recorded_parts is not None and face_to_record(part, {}).get("decisions") != recorded_parts[part.id].get("decisions"):
            raise ValueError(f"{part.name}: Measure options changed after the split.")


def _split_photo_choices(choices, points, carries_scans):
    """Keep the restrictions that still apply to the part's observations."""
    photos = tuple(name for name in choices.scope_photo if name in points)
    if carries_scans:
        return replace(choices, scope_photo=photos, approved=None)
    return FaceDecisions(scope=None if choices.scope is None else (), scope_photo=photos)


def _restore_split_exclusions(restored, parts, records):
    """Keep a Mark exclusion that the operator separately undid after splitting."""
    for part in parts:
        expected = records[part.id]
        actual = face_to_record(part, {})
        if part.id == restored.id:
            expected_choices = dict(expected.get("decisions", {}))
            actual_choices = dict(actual.get("decisions", {}))
            before = {tuple(mark) for mark in expected_choices.pop("excluded_marks", ())}
            after = {tuple(mark) for mark in actual_choices.pop("excluded_marks", ())}
            released = before - after
            if after <= before and released <= set(restored.decisions.excluded_marks):
                kept = tuple(mark for mark in restored.decisions.excluded_marks if mark not in released)
                restored.decisions = replace(restored.decisions, excluded_marks=kept)
                expected = _without_mark_exclusions(expected, expected_choices)
                actual = _without_mark_exclusions(actual, actual_choices)
        if actual != expected:
            raise ValueError("The faces changed since the split.")


def _without_mark_exclusions(record, choices):
    values = {key: value for key, value in record.items() if key != "decisions"}
    if choices:
        values["decisions"] = choices
    return values
