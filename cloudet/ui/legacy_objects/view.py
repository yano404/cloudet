"""Objects preview used by the old window's Register browser."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from cloudet.objects.assign import MarkAssignment, MarkFace, face_geom, overlaps
from cloudet.ui.legacy_objects.migrate import migrate_faces
from cloudet.objects.model import Objects
from cloudet.ui.legacy_objects.photo import objects_from_photo


def _suggest(root: Path, objs: Objects, photo: dict):
    """rule 3 for faces.json names without stickers: each member plane (registered) against the photogrammetry
    faces (their points moved by the registration's similarity)."""
    from cloudet.registration.faces import face_planes_shown
    from cloudet.registration.propagate import load_pose_covariance

    from cloudet.objects.project import _similarity

    sim = _similarity(root)
    if sim is None:
        return None
    M, t = sim
    try:
        T = load_pose_covariance(root).transforms
    except (FileNotFoundError, KeyError):  # no registration: no geometry (anything else is an error, raised)
        return None
    geoms = {}
    for _o, f in objs.faces():
        P = np.array([M @ photo[n] + t for n in f.photo if n in photo])
        g = face_geom(f.id, P) if len(P) >= 3 else None
        if g is not None:
            geoms[f.id] = g
    cache = {}

    def suggest(name: str):
        from cloudet.registration.named_faces import load_faces

        faces = load_faces(root)
        hits = {}
        for m in faces.faces.get(name, ()):
            if m.phase != "measure" or m.scan not in T:
                continue
            key = (m.scan, m.group, m.plane_index)
            if key not in cache:
                got = face_planes_shown(root, "measure", [key], 2000, read_only=True)
                cache[key] = got[0] if got else None
            if cache[key] is None:
                continue
            fp, pts = cache[key][0], cache[key][1]
            R, tr = T[m.scan][:3, :3], T[m.scan][:3, 3]
            P = pts @ R.T + tr
            for fid, g in geoms.items():
                ok, d, a = overlaps(g, R @ fp.normal, P)
                if ok and (fid not in hits or d < hits[fid][0]):
                    hits[fid] = (d, a)
        return sorted(((f, d, a) for f, (d, a) in hits.items()), key=lambda x: x[1])
    return suggest


def fill_legacy_objects(v):
    from cloudet.objects.project import register_groups
    from cloudet.registration.named_faces import load_faces

    root, photo = v.root, v.photo
    fj = root / "measure" / "faces.json"
    fj_sha = hashlib.sha256(fj.read_bytes()).hexdigest() if fj.is_file() else None
    if v.made_now:
        v.objects, v.notes = objects_from_photo(photo)
        gids = {(sid, str(g.doc.get("name", f"G{g.doc.get('group_id')}"))): int(g.doc.get("group_id"))
                for sid, g in register_groups(root)}
        faces = load_faces(root)
        if faces.faces:
            migrate_faces(v.objects, faces, group_ids=gids, suggest=_suggest(root, v.objects, photo),
                                        faces_sha256=fj_sha)
    else:
        then = (v.objects.origin.get("faces.json") or {}).get("sha256")
        if then is not None and then != fj_sha:
            v.notes.append("measure/faces.json changed since objects.json was made from it (Measure still writes "
                           "faces.json; the objects do not follow it)")


def decorate_migrated_face(node, face):
    if (face.made or {}).get("by") == "faces.json":
        node.flag = "faces.json"
        node.label = f"{face.name}  [faces.json]"
        node.info = "from faces.json · no stickers, no known name" + (" · " + node.info if node.info else "")
        node.tip = ("a name of measure/faces.json that went to no face (no stickers, not a known name): kept as it "
                    "is, not renamed by a guess; move it to an object by hand")


def assign_mark_faces_from_stickers(objs: Objects, marks: list[MarkFace]) -> MarkAssignment:
    """Each Mark face to the one face its stickers' photogrammetry names are on. A Register plane is in one face
    only: one already kept in a face (named in faces.json) is not given again — to that face it is there once,
    to another one it is not given and said."""
    named = {s.mark_key: f.id for _o, f in objs.faces() for s in f.sources if s.kind == "mark"}
    out = MarkAssignment()
    for m in marks:
        key = (m.scan, m.group_id, m.plane_index)
        if not m.circles:
            out.not_given.append((m, "no stickers found on it"))
            continue
        if not m.markers:
            out.not_given.append((m, f"{m.circles} circle(s), none exported to markers.json"))
            continue
        if not m.photo:
            out.not_given.append((m, f"stickers {', '.join(m.markers)} matched to no photogrammetry point"))
            continue
        faces = {}
        for n in m.photo:
            f = objs.face_of_photo(n)
            faces.setdefault(None if f is None else f.id, []).append(n)
        known = {fid: ns for fid, ns in faces.items() if fid is not None}
        if not known:
            out.not_given.append((m, f"its photogrammetry points {', '.join(m.photo)} are on no face"))
        elif len(known) > 1:
            why = "points to " + " and ".join(f"{fid} ({', '.join(ns)})" for fid, ns in sorted(known.items()))
            out.not_given.append((m, why + ": not used (pick it again in Measure)"))
            out.warnings.append(f"{m.scan} {m.group or m.group_id} p{m.plane_index}: {why}")
        elif key in named:
            fid = next(iter(known))
            if named[key] == fid:
                out.not_given.append((m, f"kept in {fid} already (named in faces.json); not given twice"))
            else:
                why = f"named {named[key]} in faces.json, its stickers point to {fid}"
                out.not_given.append((m, why + ": not given (a Register plane is in one face)"))
                out.warnings.append(f"{m.scan} {m.group or m.group_id} p{m.plane_index}: {why}")
        else:
            out.given[key] = next(iter(known))
    return out


def _preview_proposal_words(proposal):
    from cloudet.objects.tree import proposal_words

    text, tip = proposal_words({k: v for k, v in proposal.items() if k != "follows_name_rules"})
    tip = tip.removesuffix(". A person applies a split.")
    numbered = "yes" if proposal.get("follows_face_numbers") else "no"
    return text, f"{tip}. Follows the names' face numbers: {numbered}. A person applies a split (not here)."


def load_preview_tree(root):
    """Show the original browser's inferred faces without saving assignments."""
    from cloudet.objects.assign import mark_sources
    from cloudet.objects.project import mark_faces, project_inputs
    from cloudet.objects.tree import tree_with_observations

    view = project_inputs(root)
    fill_legacy_objects(view)
    view.problems = view.objects.problems()
    view.marks = mark_faces(view.root)
    view.assignment = assign_mark_faces_from_stickers(view.objects, view.marks)
    view.mark_sources = mark_sources(view.objects, view.marks, view.assignment)
    return tree_with_observations(view, inclusive_near=True, describe_proposal=_preview_proposal_words,
                                  decorate_face=decorate_migrated_face)
