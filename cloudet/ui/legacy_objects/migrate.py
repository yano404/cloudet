"""``measure/faces.json`` read as objects and faces (nothing in it lost; nothing written here).

Each name of faces.json goes to a face of the objects made from the photogrammetry names:

1. by its stickers (its "stickers" setting): the face they are on. When names of faces.json share one face out
   along its stepped levels exactly as that face's proposal does (B1_D_1 and B1_D_2), the proposal is applied
   with their names (two independent sources agree: the points' levels and a person's saved names) and the
   edit says so; otherwise the names are joined into the face and that is said.
2. by its name (SYMBOL_DIRECTION, "_st" / "_1" ignored): the face of that symbol and direction.
3. else it stays a face of its own, unassigned (U, L, floor28 …), and the faces it overlaps are suggested
   (rule 3 of a P, when the geometry is given) — said, not followed.

Its members become sources: a Measure member a pick referring to its saved group (``ref``), a Register member a
Mark face given by name (kept, marked as from faces.json: the browser also assigns Mark faces by their stickers). Its settings, including the face error, LLP, excluded
scans and plane settings, are kept in the face's ``made``.
"""

from __future__ import annotations

import re

from cloudet.objects.model import Face, Objects, Source, now
from cloudet.ui.legacy_objects.names import SYMBOL_ALIASES

__all__ = ["migrate_faces"]

_NAME = re.compile(r"^(?P<sym>[A-Za-z][A-Za-z0-9]*?)_(?P<dir>[LRTUDB])(?:_(?:st|\d+))*$")


def _sources(faces, name: str, group_ids: dict) -> tuple[list[Source], list[str]]:
    """The name's members as sources: its Measure members as one pick per scan (their planes as ``refs``, a
    union), its Register members as Mark faces (with their fingerprints). A member whose group is gone is said
    (it stays in the face's record of faces.json, ``made``)."""
    out, notes, picks = [], [], {}
    for m in faces.faces[name]:
        if m.phase == "measure":
            picks.setdefault(m.scan, []).append((m.phase, m.group, m.plane_index, m.fingerprint))
        else:
            gid = group_ids.get((m.scan, m.group))
            if gid is None:
                notes.append(f"{name}: {m.label} — no such Register group now; kept in its record, not a source")
                continue
            out.append(Source("mark", m.scan, gid, m.plane_index, group=m.group, fingerprint=m.fingerprint))
    out += [Source("pick", sid, refs=tuple(refs)) for sid, refs in picks.items()]
    return out, notes


def _join(face: Face, sources: list[Source]) -> None:
    """``sources`` into ``face``: one pick per scan (refs joined), a Mark face once."""
    for s in sources:
        if s.kind == "pick":
            old = next((x for x in face.sources if x.kind == "pick" and x.scan == s.scan), None)
            if old is not None:
                refs = old.refs + tuple(r for r in s.refs if r not in old.refs)
                face.sources[face.sources.index(old)] = Source("pick", s.scan, region=old.region, refs=refs)
                continue
        elif any(x.kind == "mark" and x.mark_key == s.mark_key for x in face.sources):
            continue
        face.sources.append(s)


def _record(faces, name: str, how: str, at: str) -> dict:
    """The name as faces.json has it, whole: members (with fingerprints) and every setting (stickers too)."""
    return {"name": name, "how": how, "at": at, "members": [m.to_json() for m in faces.faces[name]],
            "settings": dict(faces.settings.get(name) or {})}


def migrate_faces(objs: Objects, faces, *, group_ids: dict | None = None, suggest=None,
                  at: str | None = None, faces_sha256: str | None = None) -> list[str]:
    """Put the names of ``faces`` (NamedFaces) into ``objs`` (changed in place). ``group_ids``: (scan, Register
    group name) -> group_id. ``suggest(name) -> [(face id, mm, deg)]``: faces a name without stickers overlaps
    (rule 3). Returns the notices."""
    at = at or now()
    group_ids = group_ids or {}
    notes = []
    objs.origin["faces.json"] = {"sha256": faces_sha256, "at": at, "names": faces.names()}
    by_face: dict = {}  # face id -> [(faces.json name, its stickers)]
    rest = []
    for name in faces.names():
        stickers = list(faces.setting(name, "stickers") or ())
        hit = {}
        for s in stickers:
            f = objs.face_of_photo(s)
            hit.setdefault(None if f is None else f.id, []).append(s)
        known = {k: v for k, v in hit.items() if k is not None}
        if None in hit:
            notes.append(f"{name}: stickers {', '.join(hit[None])} are not photogrammetry points of any face")
        if len(known) == 1:
            by_face.setdefault(next(iter(known)), []).append((name, stickers))
        elif len(known) > 1:
            notes.append(f"{name}: its stickers are on " + ", ".join(sorted(known)) + "; joined to the first")
            by_face.setdefault(sorted(known)[0], []).append((name, stickers))
        else:
            rest.append(name)

    for fid, items in by_face.items():
        face = objs.face(fid)
        pr = next((p for p in objs.proposals if p.get("face") == fid and p.get("status") == "proposed"), None)
        parts = None
        if pr is not None and len(items) == len(pr["parts"]):
            match = []
            for name, st in items:
                k = [i for i, part in enumerate(pr["parts"]) if set(st) <= set(part)]
                match.append(k[0] if len(k) == 1 else None)
            if None not in match and len(set(match)) == len(match):
                parts = match
        if parts is not None:
            order = sorted(range(len(items)), key=lambda j: parts[j])
            names = [items[j][0] for j in order]
            new = objs.split_face(fid, [pr["parts"][parts[j]] for j in order], names=names, picks_to=0, at=at)
            objs.edits[-1]["op"] = "split face (faces.json agrees with the proposal)"
            for g, j in zip(new, order):
                name = items[j][0]
                g.sources = []
                src, extra = _sources(faces, name, group_ids)
                _join(g, src)
                notes += extra
                g.made = {"by": "split", "of": fid, "faces.json": [
                    _record(faces, name, "its stickers; the face split as faces.json and the proposal agree", at)]}
            continue
        for name, st in items:
            src, extra = _sources(faces, name, group_ids)
            notes += extra
            _join(face, src)
            face.made.setdefault("faces.json", []).append(_record(faces, name, "its stickers", at))
        if len(items) > 1:
            notes.append(f"{fid}: faces.json names {', '.join(n for n, _s in items)} joined into it"
                         + (" (they do not follow its proposed levels)" if pr is not None else ""))

    for name in rest:
        m = _NAME.match(name)
        target = None
        if m:
            sym = SYMBOL_ALIASES.get(m.group("sym").upper(), m.group("sym").upper())
            try:
                target = objs.face(f"{sym}_{m.group('dir')}")
            except KeyError:
                target = None
        src, extra = _sources(faces, name, group_ids)
        notes += extra
        if target is not None:
            _join(target, src)
            target.made.setdefault("faces.json", []).append(_record(faces, name, "its name", at))
            notes.append(f"{name}: no stickers; into {target.id} by its name")
            continue
        shown = name if not any(g.name == name for _o, g in objs.faces()) else f"{name} (faces.json)"
        face = objs.add_face(Face(f"fj_{name}", shown, None, (), [],
                                  {"by": "faces.json", "faces.json": [_record(faces, name, "no stickers, no known name", at)]}))
        _join(face, src)
        sug = suggest(name) if suggest is not None else []
        if sug:
            notes.append(f"{name}: unassigned; it overlaps " + ", ".join(f"{f} ({d:.1f} mm, {a:.1f}°)" for f, d, a in sug)
                         + " (rule 3; not followed)")
        else:
            notes.append(f"{name}: unassigned (no stickers, its name is no face's, it overlaps no face)")
    return notes
