"""Everything of :mod:`cloudet.objects` for one project folder, read only (``cloudet objects``): the objects (from
``objects/objects.json``, or — none yet — made from the photogrammetry names with faces.json migrated into
them), the Mark faces given by their stickers and those not given with why, the reference points, and whether
the solutions are stale. Nothing is written.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from cloudet.objects.assign import MarkFace, assign_mark_faces, assign_mark_faces_from_stickers, face_geom, mark_sources, overlaps
from cloudet.objects.migrate import migrate_faces
from cloudet.objects.model import Objects, load_objects
from cloudet.objects.photo import objects_from_photo
from cloudet.objects.references import import_table, load_references
from cloudet.objects.solutions import INPUTS, check_solution, input_versions, load_solutions

__all__ = ["ProjectView", "project_view"]

from cloudet.project.rules import RuleValues
_NOTE = re.compile(r"^(?P<group>.+)/cir(?P<k>\d+)$")


@dataclass
class ProjectView:
    root: Path
    photo_source: str
    photo: dict  # name -> xyz (photogrammetry frame)
    objects: Objects
    made_now: bool  # True: no objects.json; made from the names (and faces.json migrated) for this view
    notes: list = field(default_factory=list)  # making the objects
    migration: list = field(default_factory=list)
    marks: list = field(default_factory=list)  # MarkFace
    assignment: object = None
    mark_sources: dict = field(default_factory=dict)
    references: object = None
    reference_source: str = ""
    reference_checks: list = field(default_factory=list)
    reference_notes: list = field(default_factory=list)
    solutions: list = field(default_factory=list)  # (Solution, stale, checks)
    solution_notes: list = field(default_factory=list)  # e.g. objects/runs/ left behind
    run_estimate: dict | None = None
    photo_vs_project: dict | None = None
    pick_counts: dict = field(default_factory=dict)  # (scan, group, plane) -> inlier count (refs read from headers)
    problems: list = field(default_factory=list)  # what must hold across faces and does not (Objects.problems)


def _photo(root: Path, csv: str | Path | None) -> tuple[dict, str]:
    from cloudet.registration.photogrammetry import load_photogrammetry, read_photogrammetry_csv

    if csv is not None:
        return {p.name: np.asarray(p.xyz, float) for p in read_photogrammetry_csv(csv)}, str(csv)
    ps = load_photogrammetry(root)
    return ({} if ps is None else {p.name: np.asarray(p.xyz, float) for p in ps.points}), \
        "registration/photogrammetry.json"


def _groups(root: Path, phase: str, scan: str | None = None):
    """(scan, GroupFiles) of the enabled scans' groups of ``phase``, read as they are (no recovery of a save that
    stopped half way: this view writes nothing)."""
    from cloudet.project.group_files import scan_groups_folder
    from cloudet.registration.faces import scan_groups_dir
    from cloudet.registration.scans import load_scans

    out = []
    scans = load_scans(root)
    for s in scans.enabled() if scans is not None else ():
        if scan is None or s.id == scan:
            found, _bad = scan_groups_folder(scan_groups_dir(root, s.id, phase))
            out += [(s.id, g) for g in found]
    return out


def _register_groups(root: Path):
    return _groups(root, "register")


def mark_faces(root: Path, *, values=None) -> list[MarkFace]:
    """Each Register group's plane with its stickers: the group's circles on that plane (within 3 mm and 10°;
    a circle on none of its planes is left out), the sticker names markers.json gives them (scan, "group/cirK"),
    and the photogrammetry names matched to those stickers."""
    from cloudet.registration.markers import load_markers
    from cloudet.registration.photogrammetry import load_matches

    rules = values or RuleValues()
    markers = load_markers(root)
    marker_of = {}
    for o in markers.observations if markers is not None else ():
        m = _NOTE.match(o.note or "")
        if o.kind == "sticker" and m:
            marker_of[(o.scan, m.group("group"), int(m.group("k")))] = o.marker
    matches = load_matches(root)
    photo_of = {} if matches is None else {p.marker: p.photo for p in matches.used_pairs()}
    out = []
    for sid, g in _register_groups(root):
        doc = g.doc
        gname = str(doc.get("name", f"G{doc.get('group_id')}"))
        planes = (doc.get("fit") or {}).get("planes") or []
        circles = (doc.get("fit") or {}).get("circles") or []
        on = {int(p.get("plane_index", i)): [] for i, p in enumerate(planes)}
        for c in circles:
            if c.get("center") is None:
                continue
            x = np.asarray(c["center"], float)
            nc = np.asarray(c.get("normal") or [0, 0, 1], float)
            best = None
            for i, p in enumerate(planes):
                n = np.asarray(p["normal"], float)
                n = n / np.linalg.norm(n)
                d = abs(float(n @ x + float(p["d"])))
                a = float(np.degrees(np.arccos(min(1.0, abs(float(n @ nc) / np.linalg.norm(nc))))))
                if d <= rules.circle_plane_mm and a <= rules.circle_plane_deg and (best is None or d < best[0]):
                    best = (d, int(p.get("plane_index", i)))
            if best is not None:
                on[best[1]].append(int(c.get("circle_index", 0)))
        for k, cis in sorted(on.items()):
            mk = tuple(sorted({marker_of[(sid, gname, ci)] for ci in cis if (sid, gname, ci) in marker_of}))
            ph = tuple(sorted({photo_of[m] for m in mk if m in photo_of}))
            out.append(MarkFace(sid, int(doc.get("group_id")), k, gname, len(cis), mk, ph))
    return out


def _similarity(root: Path):
    p = root / "registration" / "transforms.json"
    if not p.is_file():
        return None
    sim = (json.loads(p.read_text(encoding="utf-8")).get("photogrammetry") or {}).get("similarity")
    if sim is None:
        return None
    return float(sim.get("scale", 1.0)) * np.asarray(sim["rotation"], float), np.asarray(sim["translation"], float)


def _suggest(root: Path, objs: Objects, photo: dict):
    """rule 3 for faces.json names without stickers: each member plane (registered) against the photogrammetry
    faces (their points moved by the registration's similarity)."""
    from cloudet.registration.faces import face_planes_shown
    from cloudet.registration.propagate import load_pose_covariance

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


def project_view(root: str | Path, *, photo_csv: str | Path | None = None, manual: bool = False) -> ProjectView:
    from cloudet.registration.markers import load_markers
    from cloudet.registration.named_faces import load_faces
    from cloudet.registration.scans import load_scans

    root = Path(root)
    photo, photo_src = _photo(root, photo_csv)
    objs = load_objects(root)
    v = ProjectView(root, photo_src, photo, objs if objs is not None else Objects(), objs is None)
    fj = root / "measure" / "faces.json"
    fj_sha = hashlib.sha256(fj.read_bytes()).hexdigest() if fj.is_file() else None
    if objs is None and not manual:
        v.objects, v.notes = objects_from_photo(photo)
        gids = {(sid, str(g.doc.get("name", f"G{g.doc.get('group_id')}"))): int(g.doc.get("group_id"))
                for sid, g in _register_groups(root)}
        faces = load_faces(root)
        if faces.faces:
            v.migration = migrate_faces(v.objects, faces, group_ids=gids, suggest=_suggest(root, v.objects, photo),
                                        faces_sha256=fj_sha)
    elif objs is not None:
        then = (objs.origin.get("faces.json") or {}).get("sha256")
        if then is not None and then != fj_sha:
            v.notes.append("measure/faces.json changed since objects.json was made from it (Measure still writes "
                           "faces.json; the objects do not follow it)")
    v.problems = v.objects.problems()
    if photo_csv is not None:  # the table given against the project's own
        own, _ = _photo(root, None)
        common = sorted(set(own) & set(photo))
        d = [float(np.linalg.norm(own[n] - photo[n])) for n in common]
        v.photo_vs_project = {"project": len(own), "given": len(photo), "common": len(common),
                              "only_given": len(set(photo) - set(own)), "only_project": sorted(set(own) - set(photo)),
                              "max_mm": max(d) if d else None, "median_mm": float(np.median(d)) if d else None}
    if manual:
        from cloudet.project.store import load_settings

        v.marks = mark_faces(root, values=load_settings(root).rules)
    else:
        v.marks = mark_faces(root)
    assign = assign_mark_faces if manual else assign_mark_faces_from_stickers
    v.assignment = assign(v.objects, v.marks)
    v.mark_sources = mark_sources(v.objects, v.marks, v.assignment)
    for _o, f in v.objects.faces():
        for s in f.sources:
            for _ph, g, k, _fp in s.refs:
                v.pick_counts[(s.scan, g, k)] = _inlier_count(root, s.scan, g, k)

    # reference points
    scans = load_scans(root)
    scan_ids = [s.id for s in scans.scans] if scans is not None else []
    markers = load_markers(root)
    refs = load_references(root)
    if refs is not None:
        v.references, v.reference_source = refs, "objects/references.json"
    elif (root / "cones_import.csv").is_file():
        known = {o.marker for o in markers.observations} if markers is not None else None
        v.references, v.reference_checks = import_table(root / "cones_import.csv", scans=scan_ids, known_ids=known)
        v.reference_source = "cones_import.csv (no objects/references.json yet)"
    if markers is not None and v.references is not None:
        cones = [o for o in markers.observations if o.kind != "sticker"]
        have = {(o.scan, p.name): o.xyz for p in v.references.points for o in p.observations}
        same = sum(1 for o in cones if (o.scan, o.marker) in have
                   and np.allclose(have[(o.scan, o.marker)], o.xyz, atol=1e-6))
        v.reference_notes.append(f"markers.json has {len(cones)} cone observations; {same} are the same as here "
                                 f"(1 µm), {len(cones) - same} not here or different")
    # solutions
    from cloudet.objects.solutions import runs_left_behind

    left = runs_left_behind(root) or (
        "objects/runs/ is there (made before runs were called solutions): the new window moves it to "
        "objects/solutions/ when it opens the project" if (Path(root) / "objects" / "runs").is_dir() else "")
    if left:
        v.solution_notes.append(left)
    for r in load_solutions(root):
        stale, checks = check_solution(root, r)
        v.solutions.append((r, stale, checks))
    if not v.solutions:
        v.run_estimate = _estimate(root)
    return v


def _inlier_count(root: Path, scan: str, group: str, k: int) -> int | None:
    for _sid, g in _groups(root, "measure", scan):
        if str(g.doc.get("name", "")) == group:
            f = g.inliers.get(("planes", k))
            return None if f is None else int(np.load(f, mmap_mode="r").shape[0])
    return None


def _estimate(root: Path) -> dict | None:
    """No run record: the registration's transforms.json against its inputs' times — an estimate only (it holds
    no input versions)."""
    p = root / "registration" / "transforms.json"
    if not p.is_file():
        return None
    created = json.loads(p.read_text(encoding="utf-8")).get("created")
    if not created:
        return None
    t = datetime.fromisoformat(created).timestamp()
    newer = {}
    for kind, name in INPUTS.items():
        f = root / name
        if f.exists() and f.stat().st_mtime > t:
            newer[kind] = (str(f.relative_to(root)), datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(timespec="seconds"))
    return {"transforms_created": created, "inputs_newer": newer, "versions_now": input_versions(root)}
