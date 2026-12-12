"""Read the project objects, explicit plane assignments and registration inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from cloudet.data.registration_files import transforms_path
from cloudet.data.files import capture_reads, content_digest
from cloudet.data.mark_planes.reader import PlaneFiles
from cloudet.register.assign import MarkPlane, assign_mark_planes, mark_sources
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects
from cloudet.data.references import load_references
from cloudet.data.reference_tables import import_table
from cloudet.data.input_versions import INPUTS, input_versions
from cloudet.data.solutions import check_solution, load_solutions

__all__ = ["ObjectReportInputs", "object_report_inputs", "register_planes"]

from cloudet.data.rules import RuleValues
from cloudet.data.formats import TRANSFORMS, load_payload


@dataclass
class ObjectReportInputs:
    """Data used to write an object report."""

    root: Path
    photo_source: str
    photo: dict  # name -> xyz (photogrammetry frame)
    objects: Objects
    made_now: bool  # True when objects.json has not been created
    notes: list = field(default_factory=list)  # making the objects
    marks: list = field(default_factory=list)  # MarkPlane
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
    from cloudet.data.photo_tables import read_photogrammetry_csv
    from cloudet.data.photogrammetry import load_photogrammetry

    if csv is not None:
        return {p.name: np.asarray(p.xyz, float) for p in read_photogrammetry_csv(csv)}, str(csv)
    ps = load_photogrammetry(root)
    return ({} if ps is None else {p.name: np.asarray(p.xyz, float) for p in ps.points}), \
        "registration/photogrammetry.json"


def register_planes(root: Path, *, plane_ids=None, scans=None):
    """Read the fitted planes of the enabled scans without recovering files."""
    from cloudet.data.layout import scan_dir
    from cloudet.data.mark_planes.files import scan_planes_folder
    from cloudet.data.mark_planes.paths import planes_dir
    from cloudet.data.scans import load_scans

    scans = load_scans(root) if scans is None else scans
    for scan in scans.enabled() if scans is not None else ():
        if plane_ids is not None and scan.id not in plane_ids:
            continue
        requested = None if plane_ids is None else plane_ids[scan.id]
        found, _bad = scan_planes_folder(planes_dir(scan_dir(root, scan.id)), plane_ids=requested)
        yield from ((scan.id, plane) for plane in found)


def mark_planes(root: Path, *, values=None) -> list[MarkPlane]:
    """List the marked planes and their named markers and photogrammetry points."""
    from cloudet.data.markers import load_markers
    from cloudet.data.photo_matches import load_matches

    return [surface.mark for surface in
            read_mark_surfaces(root, load_markers(root), load_matches(root), values or RuleValues())]


def assigned_mark_planes(root, planes_by_scan, scans, markers, matches, values):
    """Resolve only the marked planes referred to by saved object faces."""
    if not planes_by_scan:
        return []
    return [surface.mark for surface in
            read_mark_surfaces(root, markers, matches, values, plane_ids=planes_by_scan, scans=scans)]


@dataclass(frozen=True)
class MarkSurface:
    """A saved plane's attachments and its pairs, read at the same version."""

    mark: MarkPlane
    files: PlaneFiles


def read_mark_surfaces(root, markers, matches, rules, *, plane_ids=None, scans=None):
    """Read the fitted planes and resolve the pairs that sit on each surface."""
    marker_of = {(row.scan, row.plane_id, row.circle_index): row.marker
                 for row in (markers.observations if markers is not None else ())
                 if row.kind == "sticker" and row.plane_id is not None and row.circle_index is not None}
    photo_of = {} if matches is None else {pair.marker: pair.photo for pair in matches.used_pairs()}
    with capture_reads() as records:
        planes = list(register_planes(root, plane_ids=plane_ids, scans=scans))
    out = []
    for scan, record in planes:
        fit = record.doc.get("fit") or {}
        geometry = fit.get("plane")
        if geometry is None:
            continue
        circle_ids = tuple(sorted(int(circle.get("circle_index", 0)) for circle in fit.get("circles", ())
                                  if _on_plane(circle, geometry, rules)))
        names = tuple(sorted({marker_of[scan, record.plane_id, index] for index in circle_ids
                              if (scan, record.plane_id, index) in marker_of}))
        photos = tuple(sorted({photo_of[name] for name in names if name in photo_of}))
        fingerprint = content_digest(records[record.source.resolve()])
        label = str(record.doc.get("name", f"p{record.plane_id}"))
        mark = MarkPlane(scan, record.plane_id, label, len(circle_ids), names, photos, circle_ids, fingerprint)
        out.append(MarkSurface(mark, record))
    return out


def _on_plane(circle, plane, rules):
    if circle.get("center") is None:
        return False
    centre = np.asarray(circle["center"], float)
    circle_normal = np.asarray(circle.get("normal") or [0, 0, 1], float)
    normal = np.asarray(plane["normal"], float)
    normal /= np.linalg.norm(normal)
    distance = abs(float(normal @ centre + float(plane["d"])))
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(normal @ circle_normal) / np.linalg.norm(circle_normal))))))
    return distance <= rules.circle_plane_mm and angle <= rules.circle_plane_deg


def photogrammetry_similarity(root: Path):
    """Return the linear part and translation of the saved similarity to photogrammetry."""
    p = transforms_path(root)
    if not p.is_file():
        return None
    sim = (load_payload(p, TRANSFORMS).get("photogrammetry") or {}).get("similarity")
    if sim is None:
        return None
    return float(sim.get("scale", 1.0)) * np.asarray(sim["rotation"], float), np.asarray(sim["translation"], float)


def _read_object_report_inputs(root: str | Path, *, photo_csv: str | Path | None = None) -> ObjectReportInputs:
    """Read the persisted objects, points and solutions for the report."""
    from cloudet.data.markers import load_markers
    from cloudet.data.scans import load_scans

    root = Path(root)
    photo, photo_src = _photo(root, photo_csv)
    objs = load_objects(root)
    v = ObjectReportInputs(root, photo_src, photo, objs if objs is not None else Objects(), objs is None)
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
    from cloudet.data.solutions import runs_left_behind

    left = runs_left_behind(root) or (
        "Reading solutions from their original folder" if (Path(root) / "objects" / "runs").is_dir() else "")
    if left:
        v.solution_notes.append(left)
    for r in load_solutions(root):
        stale, checks = check_solution(root, r)
        v.solutions.append((r, stale, checks))
    if not v.solutions:
        v.run_estimate = _estimate(root)
    return v


def object_report_inputs(root: str | Path, *, photo_csv: str | Path | None = None) -> ObjectReportInputs:
    """Use the face memberships explicitly recorded in the objects."""
    from cloudet.data.settings import load_settings

    view = _read_object_report_inputs(root, photo_csv=photo_csv)
    view.problems = view.objects.problems()
    view.marks = mark_planes(view.root, values=load_settings(view.root).rules)
    view.assignment = assign_mark_planes(view.objects, view.marks)
    view.mark_sources = mark_sources(view.objects, view.marks, view.assignment)
    return view


def _estimate(root: Path) -> dict | None:
    """No run record: the registration's transforms.json against its inputs' times — an estimate only (it holds
    no input versions)."""
    p = transforms_path(root)
    if not p.is_file():
        return None
    created = load_payload(p, TRANSFORMS).get("created")
    if not created:
        return None
    t = datetime.fromisoformat(created).timestamp()
    newer = {}
    for kind, name in INPUTS.items():
        f = root / name
        if f.exists() and f.stat().st_mtime > t:
            newer[kind] = (str(f.relative_to(root)), datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(timespec="seconds"))
    return {"transforms_created": created, "inputs_newer": newer, "versions_now": input_versions(root)}
