"""Read the project objects, explicit plane assignments and registration inputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from cloudet.registration.files import transforms_path
from cloudet.project.files import capture_reads, content_digest
from cloudet.objects.assign import MarkFace, assign_mark_faces, mark_sources
from cloudet.objects.model import Objects, load_objects
from cloudet.objects.references import import_table, load_references
from cloudet.objects.solutions import INPUTS, check_solution, input_versions, load_solutions

__all__ = ["ProjectView", "project_inputs", "project_view", "register_groups"]

from cloudet.project.rules import RuleValues
_NOTE = re.compile(r"^(?P<group>.+)/cir(?P<k>\d+)$")


@dataclass
class ProjectView:
    root: Path
    photo_source: str
    photo: dict  # name -> xyz (photogrammetry frame)
    objects: Objects
    made_now: bool  # True when objects.json has not been created
    notes: list = field(default_factory=list)  # making the objects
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
    problems: list = field(default_factory=list)  # what must hold across faces and does not (Objects.problems)


def _photo(root: Path, csv: str | Path | None) -> tuple[dict, str]:
    from cloudet.registration.photogrammetry import load_photogrammetry, read_photogrammetry_csv

    if csv is not None:
        return {p.name: np.asarray(p.xyz, float) for p in read_photogrammetry_csv(csv)}, str(csv)
    ps = load_photogrammetry(root)
    return ({} if ps is None else {p.name: np.asarray(p.xyz, float) for p in ps.points}), \
        "registration/photogrammetry.json"


def register_groups(root: Path):
    """Read the enabled scans' Register groups without recovering or saving files."""
    from cloudet.project.group_files import scan_groups_folder
    from cloudet.registration.faces import scan_groups_dir
    from cloudet.registration.scans import load_scans

    scans = load_scans(root)
    for scan in scans.enabled() if scans is not None else ():
        found, _bad = scan_groups_folder(scan_groups_dir(root, scan.id, "register"))
        yield from ((scan.id, group) for group in found)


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
    with capture_reads() as group_records:
        groups = list(register_groups(root))
    for sid, g in groups:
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
        fingerprint = content_digest(group_records[g.source.resolve()]) if on else ""
        for k, cis in sorted(on.items()):
            mk = tuple(sorted({marker_of[(sid, gname, ci)] for ci in cis if (sid, gname, ci) in marker_of}))
            ph = tuple(sorted({photo_of[m] for m in mk if m in photo_of}))
            out.append(MarkFace(sid, int(doc.get("group_id")), k, gname, len(cis), mk, ph, tuple(sorted(cis)), fingerprint))
    return out


def _similarity(root: Path):
    p = transforms_path(root)
    if not p.is_file():
        return None
    sim = (json.loads(p.read_text(encoding="utf-8")).get("photogrammetry") or {}).get("similarity")
    if sim is None:
        return None
    return float(sim.get("scale", 1.0)) * np.asarray(sim["rotation"], float), np.asarray(sim["translation"], float)


def project_inputs(root: str | Path, *, photo_csv: str | Path | None = None) -> ProjectView:
    """Read the persisted objects, points, and solutions used by both browsers."""
    from cloudet.registration.markers import load_markers
    from cloudet.registration.scans import load_scans

    root = Path(root)
    photo, photo_src = _photo(root, photo_csv)
    objs = load_objects(root)
    v = ProjectView(root, photo_src, photo, objs if objs is not None else Objects(), objs is None)
    if photo_csv is not None:  # the table given against the project's own
        own, _ = _photo(root, None)
        common = sorted(set(own) & set(photo))
        d = [float(np.linalg.norm(own[n] - photo[n])) for n in common]
        v.photo_vs_project = {"project": len(own), "given": len(photo), "common": len(common),
                              "only_given": len(set(photo) - set(own)), "only_project": sorted(set(own) - set(photo)),
                              "max_mm": max(d) if d else None, "median_mm": float(np.median(d)) if d else None}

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


def project_view(root: str | Path, *, photo_csv: str | Path | None = None) -> ProjectView:
    """Use the face memberships explicitly recorded in the objects."""
    from cloudet.project.store import load_settings

    view = project_inputs(root, photo_csv=photo_csv)
    view.problems = view.objects.problems()
    view.marks = mark_faces(view.root, values=load_settings(view.root).rules)
    view.assignment = assign_mark_faces(view.objects, view.marks)
    view.mark_sources = mark_sources(view.objects, view.marks, view.assignment)
    return view


def _estimate(root: Path) -> dict | None:
    """No run record: the registration's transforms.json against its inputs' times — an estimate only (it holds
    no input versions)."""
    p = transforms_path(root)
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
