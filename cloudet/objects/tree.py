"""Register's Objects tab, read only: object › face › photogrammetry point (with the sticker it is matched to) ›
the scans that observe that sticker. Built from the project object view and its matches.

A point matched to a sticker shows the sticker and the match distance, marked when it is near the 2 mm limit
(1.5 mm or more); a point with no sticker shows the nearest sticker (the registration's stickers, the point moved
by the matching's similarity: information only); a face with a split proposed, not applied, is marked (a person
applies it; nothing here changes it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["NEAR_LIMIT_MM", "Node", "TreeSummary", "load_objects_tree", "objects_tree", "proposal_words"]

from cloudet.project.rules import PHOTO_NEAR_MM as NEAR_LIMIT_MM, PHOTO_MATCH_MM


@dataclass
class Node:
    label: str
    info: str = ""  # the second column
    flag: str = ""  # "near limit" | "no sticker" | "excluded" | "proposed" | "" …
    tip: str = ""
    data: tuple | None = None  # ("object", id) | ("face", id) | ("photo", name, marker | None) | ("obs", scan, marker)
    children: list = field(default_factory=list)
    proposal: dict | None = None  # a split proposed for this face (the new window words it its own way)


@dataclass
class TreeSummary:
    points: int = 0
    matched: int = 0
    unmatched: int = 0
    near_limit: int = 0
    excluded: int = 0
    proposed: int = 0
    notes: list = field(default_factory=list)

    def text(self) -> str:
        return (f"Photogrammetry: {self.matched} of {self.points} points matched · {self.unmatched} without a "
                f"sticker · {self.near_limit} near the limit · {self.excluded} excluded · {self.proposed} split(s) "
                "proposed")


def _nearest(view, matches, markers, transforms) -> dict:
    """Unmatched photogrammetry point -> (sticker, mm): the registration's stickers, the point moved by the
    matching's similarity. Empty without a registration or a matching."""
    from cloudet.registration.photogrammetry import llp_sticker_points

    if matches is None or markers is None or not transforms:
        return {}
    llp = llp_sticker_points(markers, transforms)
    if not llp:
        return {}
    names = sorted(llp)
    A = np.array([llp[n] for n in names])
    S = matches.similarity
    out = {}
    for n in matches.unmatched_photo:
        if n in view.photo:
            x = S.apply(np.asarray(view.photo[n], float)[None])[0]
            d = np.linalg.norm(A - x, axis=1)
            k = int(np.argmin(d))
            out[n] = (names[k], float(d[k]))
    return out


def proposal_words(pr: dict, *, legacy=False) -> tuple[str, str]:
    offs = [lv["offset_mm"] for lv in pr.get("levels", [])]
    sep = max(offs) - min(offs) if offs else 0.0
    if pr.get("parallel"):
        text = f"2 levels proposed ({sep:.1f} mm)" if len(offs) == 2 else f"{len(offs)} levels proposed ({sep:.1f} mm)"
    else:
        ang = max((lv["angle_deg"] or 0.0) for lv in pr["levels"])
        text = f"split proposed: not parallel ({ang:.1f}°)"
    tip = "; ".join(f"level at {lv['offset_mm']:+.1f} mm: {', '.join(lv['photo'])}" for lv in pr.get("levels", []))
    if legacy:
        tip += f". Follows the names' face numbers: {'yes' if pr.get('follows_face_numbers') else 'no'}."
    elif "follows_name_rules" in pr:
        tip += f". Follows the project's face rules: {'yes' if pr['follows_name_rules'] else 'no'}."
    tip += " A person applies a split (not here)." if legacy else ". A person applies a split."
    return text, tip


def objects_tree(view, *, matches=None, markers=None, transforms=None, show_unassigned_photo=False, near_mm=NEAR_LIMIT_MM, match_mm=PHOTO_MATCH_MM, decorate_legacy=None, proposals=None) -> tuple[list[Node], TreeSummary]:
    """The tree's top nodes (the objects, then the unassigned faces) and the counts for the status line."""
    used = {p.photo: p for p in (matches.used_pairs() if matches is not None else [])}
    excluded = {p.photo: p for p in (matches.pairs if matches is not None else []) if p.excluded}
    seen: dict[str, list[str]] = {}
    for o in markers.used() if markers is not None else ():
        seen.setdefault(o.marker, []).append(o.scan)
    nearest = _nearest(view, matches, markers, transforms)
    proposed = proposals if proposals is not None else {
        p["face"]: p for p in view.objects.proposals if p.get("status") == "proposed"
    }
    mark_by_face = {}
    for fid, srcs in (view.mark_sources or {}).items():
        mark_by_face[fid] = sorted({s.scan for s in srcs}, key=lambda x: (len(x), x))
    s = TreeSummary(proposed=len(proposed), notes=list(view.notes))

    def photo_node(name: str) -> Node:
        s.points += 1
        if name in used:
            p = used[name]
            s.matched += 1
            scans = sorted(set(seen.get(p.marker, [])), key=lambda x: (len(x), x))
            d = p.distance_mm
            near = d is not None and (d >= near_mm if decorate_legacy is not None else d > near_mm)
            s.near_limit += near
            node = Node(f"{name} ↔ {p.marker}", ", ".join(scans) or "no scan", "near limit" if near else "",
                        f"matched to sticker {p.marker}" + (f", {d:.2f} mm apart" if d is not None else "")
                        + (f" (near the {match_mm:g} mm limit)" if near else ""), ("photo", name, p.marker))
            if near:
                node.info = f"⚠ {d:.2f} mm · " + node.info
            node.children = [Node(sid, "observation (scan frame)", data=("obs", sid, p.marker)) for sid in scans]
            return node
        if name in excluded:
            s.excluded += 1
            p = excluded[name]
            return Node(f"{name} — excluded", f"sticker {p.marker}", "excluded",
                        f"the pair {name}–{p.marker} is excluded in photogrammetry_matches.json", ("photo", name, None))
        s.unmatched += 1
        hit = nearest.get(name)
        info = f"nearest {hit[1]:.0f} mm ({hit[0]})" if hit else "nearest: — (no registration or matching)"
        return Node(f"{name} — no marked sticker", info, "no sticker",
                    "no marked sticker within the match limit in any scan; information only", ("photo", name, None))

    def face_node(f) -> Node:
        n = Node(f.name, "", data=("face", f.id))
        scans = mark_by_face.get(f.id, [])
        n.info = ("Mark: " + ", ".join(scans)) if scans else ""
        if f.id in proposed:
            n.flag, n.proposal = "proposed", proposed[f.id]
            text, n.tip = proposal_words(proposed[f.id], legacy=decorate_legacy is not None)
            n.info = (text + (" · " + n.info if n.info else ""))
        elif (f.made or {}).get("by") == "split":
            n.info = f"split of {f.made.get('of')}" + (" · " + n.info if n.info else "")
        elif decorate_legacy is not None:
            decorate_legacy(n, f)
        n.children = [photo_node(nm) for nm in f.photo]
        if not f.photo:
            n.children = [Node("(no photogrammetry)", "", data=("face", f.id))]
        return n

    top = []
    for o in view.objects.objects:
        node = Node(o.name, "", data=("object", o.id))
        node.children = [face_node(f) for f in o.faces]
        nph = sum(len(f.photo) for f in o.faces)
        nm = sum(1 for f in o.faces for nme in f.photo if nme in used)
        node.info = f"{nm} of {nph} matched"
        top.append(node)
    if view.objects.unassigned:
        un = Node("Unassigned", f"{len(view.objects.unassigned)} faces", data=("object", None))
        un.children = [face_node(f) for f in view.objects.unassigned]
        top.append(un)
    if show_unassigned_photo:
        assigned = {name for _, face in view.objects.faces() for name in face.photo}
        names = sorted(view.photo.keys() - assigned, key=lambda name: (len(name), name))
        if names:
            top.append(Node("Unassigned photogrammetry", f"{len(names)} points", data=("unassigned photo",),
                            children=[photo_node(name) for name in names]))
    return top, s


def load_objects_tree(root: str | Path, *, manual: bool = False) -> tuple[list[Node], TreeSummary]:
    """The tree for a project folder (reads only; a few seconds on a large project: run it off the UI thread)."""
    from cloudet.objects.project import project_view
    from cloudet.registration.markers import load_markers
    from cloudet.registration.photogrammetry import load_matches
    from cloudet.registration.run import load_transforms

    view = project_view(root, manual=manual)
    try:
        transforms = load_transforms(root)
    except (OSError, ValueError, KeyError):
        transforms = None
    opts = {}
    if manual:
        from cloudet.objects.plane_levels import level_proposals
        from cloudet.project.store import load_settings

        settings = load_settings(root)
        opts.update(near_mm=settings.rules.photo_near_mm, match_mm=settings.registration.photogrammetry_match_mm,
                    proposals=level_proposals(view.objects, view.photo, settings.rules, name_rules=settings.name_rules))
    if not manual:
        from cloudet.objects.legacy_view import decorate_migrated_face

        opts["decorate_legacy"] = decorate_migrated_face
    return objects_tree(view, matches=load_matches(root), markers=load_markers(root), transforms=transforms,
                        show_unassigned_photo=manual, **opts)
